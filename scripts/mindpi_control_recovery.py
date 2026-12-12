"""Can MindPI recover real failing practice prefixes within the original horizon?

Replay the student's executed commands up to the earliest accepted Tier C turn
of each task/round/seed. Execute draw zero of that archived correction first.
Subsequent commands use fresh MindPI draw zero. No new labels enter training.
This is an assisted continuation diagnostic, separate from unassisted evaluation.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import torch
from mindpi_control_teacher import TeacherEvaluation, draw_seeds
from mindpi_poster_pools import SPLITS
from mindpi_poster_prepare import digest, read, targets
from native_vlm_features import input_sha256, native_observation
from run_mindpi_multitask_opd import CHUNK, TASKS, cases_for_task, http_json, save_json


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def episodes(original):
    """One prefix per failed episode with an accepted correction, even if very late."""
    jobs = []
    for task in TASKS:
        slug = task["slug"]
        d = original / slug
        cases = cases_for_task(original / "pools", task, "practice")
        if [c["scene_seed"] for c in cases] != SPLITS["practice"]:
            raise ValueError(f"Incorrect practice layouts for {slug}")
        sha = digest(Path(cases[0]["fresh_starts"]))
        for rnd in (1, 2):
            collection = read(d / f"collection{rnd}.json")
            incumbent = collection["incumbent"]
            prefix_root = d / f"practice{rnd}" / incumbent
            ckpt = digest(d / f"{incumbent}.pt")
            pool_file = d / f"pool{rnd}.pt"
            if (
                digest(pool_file) != collection["pool_sha256"]
                or collection["task"] != slug
                or collection["round"] != rnd
            ):
                raise ValueError("Mismatched original training pool")
            pool = load(pool_file)
            accepted = {row["request_id"]: i for i, row in enumerate(pool["rows"])}
            by_seed = {}
            for label in collection["corrections"]:
                if label["seed"] not in SPLITS["practice"] or label["source"] != "correction":
                    raise ValueError("Expected an accepted practice correction")
                by_seed.setdefault(label["seed"], []).append(label)
            for case in cases:
                seed = case["scene_seed"]
                if seed not in by_seed:
                    continue
                earliest = min(by_seed[seed], key=lambda row: row["turn"])
                turn = earliest["turn"]
                prefix = prefix_root / str(seed)
                failed = read(prefix / "result.json")
                if (
                    failed["success"]
                    or failed["seed"] != seed
                    or failed["teacher_queries"]
                    or failed["checkpoint"] != ckpt
                    or failed["pool_sha256"] != sha
                    or not 0 <= turn * CHUNK < failed["native_steps"] <= case["horizon"]
                ):
                    raise ValueError(f"Invalid failed student prefix {prefix}")
                name = f"poster-{slug}-r{rnd}-correction-{seed}-{turn}"
                saved = read(d / f"labels{rnd}/correction-{seed}/q{turn:03d}/response.json")
                reply = saved["reply"]
                if (
                    name != earliest["request_id"]
                    or name != reply["request_id"]
                    or saved["input_sha256"] != earliest["input_sha256"]
                    or pool["rows"][accepted[name]]["input_sha256"] != saved["input_sha256"]
                ):
                    raise ValueError(f"Unmatched archived label {name}")
                info = dict(
                    task=slug,
                    round=rnd,
                    split="practice",
                    seed=seed,
                    incumbent=incumbent,
                    checkpoint=ckpt,
                    pool_sha256=sha,
                    student_success=False,
                    original_native_steps=failed["native_steps"],
                    accepted_turns=sorted(r["turn"] for r in by_seed[seed]),
                    correction_turn=turn,
                    student_steps=turn * CHUNK,
                    horizon=case["horizon"],
                    remaining_steps=case["horizon"] - turn * CHUNK,
                    first_input=failed["first_input"],
                    correction_input=saved["input_sha256"],
                    archived_request_id=name,
                )
                jobs.append((info, case, prefix, reply, pool["y"][accepted[name]].clone()))
    return jobs


def replay_prefix(sim, path, info, case, prefix):
    visits = load(prefix / "visits.pt")
    archived = visits["observations"]
    obs = sim.call(dict(command="reset", case=case, output=str(path)))
    if visits["keys"][0] != info["first_input"]:
        raise ValueError("Archived student reset differs from its result")
    for i in range(info["correction_turn"] + 1):
        if i:
            # Observation i stores the previously executed chunk, from turn i-1.
            trace = archived[i]["executed"]
            if len(trace) != CHUNK:
                raise ValueError("Incomplete archived prefix chunk")
            obs = sim.call(dict(command="step", actions=[r["action"] for r in trace]))
        expected = archived[i]
        if (
            obs["done"]
            or obs["pool_sha256"] != info["pool_sha256"]
            or obs["native_steps"] != i * CHUNK
            or expected["native_steps"] != i * CHUNK
            or obs["executed"] != expected["executed"]
            or obs["raw_state"] != expected["raw_state"]
            or input_sha256(native_observation(obs)) != visits["keys"][i]
        ):
            raise ValueError(f"Prefix diverged at {info['archived_request_id']} turn {i}")
    if input_sha256(native_observation(obs)) != info["correction_input"]:
        raise ValueError("Handoff input differs from the teacher's original observation")
    return obs


def recover(run, job):
    info, case, prefix, reply, training_target = job
    slug, seed, rnd = info["task"], info["seed"], info["round"]
    path = run.root / slug / f"r{rnd}" / str(seed)
    marker = path / "result.json"
    if marker.exists():
        prior = read(marker)
        if (
            any(prior[k] != v for k, v in info.items())
            or not prior["prefix_verified"]
            or prior["model_revision"] != run.teacher["model_revision"]
        ):
            raise ValueError("Existing result differs from the current episode")
        return prior
    sim = run.client()
    obs = replay_prefix(sim, path, info, case, prefix)
    if not torch.equal(targets(reply, run.teacher), training_target):
        raise ValueError("Archived teacher chunks differ from the accepted training target")
    nonce = uuid4().hex
    turns = []
    while not obs["done"]:
        turn = info["correction_turn"] + len(turns)
        latency = None
        if turns:
            rid = f"recovery-{slug}-r{rnd}-{seed}-{turn}-{nonce}"
            seeds = draw_seeds(f"recovery-{slug}-r{rnd}", seed, turn)
            body = dict(
                request_id=rid,
                draw_seeds=seeds,
                instruction=obs["instruction"],
                images=obs["images"],
            )
            with run.lock:
                start = time.monotonic()
                reply = http_json(run.url + "/act", 180, body)
                latency = time.monotonic() - start
            if reply["request_id"] != rid or [d["seed"] for d in reply["draws"]] != seeds:
                raise ValueError(f"Incorrect recovery response {rid}")
        chunks = targets(reply, run.teacher)
        turns.append(
            dict(
                turn=turn,
                request_id=reply["request_id"],
                archived=not turns,
                draw_seeds=[d["seed"] for d in reply["draws"]],
                k=2,
                executes_draw=0,
                query_seconds=latency,
            )
        )
        actions = chunks[0, : info["horizon"] - obs["native_steps"]].tolist()
        obs = sim.call(dict(command="step", actions=actions))
    steps = obs["native_steps"] - info["student_steps"]
    if not 0 < steps <= info["remaining_steps"] or len(turns) != (steps + CHUNK - 1) // CHUNK:
        raise ValueError("Invalid continuation length")
    result = dict(
        **info,
        model_revision=run.teacher["model_revision"],
        prefix_verified=True,
        success=bool(obs["success"]),
        native_steps=obs["native_steps"],
        teacher_steps=steps,
        teacher_chunks=len(turns),
        new_teacher_queries=len(turns) - 1,
        turns=turns,
    )
    save_json(marker, result)
    print(
        slug,
        rnd,
        seed,
        "available",
        info["remaining_steps"],
        "success",
        result["success"],
        flush=True,
    )
    return result


def evaluate(pc, out, url):
    jobs = episodes(pc / "runs/mindpi-poster-20261211")
    run = TeacherEvaluation(pc, out, url)
    run.root = out / "teacher_recovery"
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        futures = [pool.submit(recover, run, job) for job in jobs]
        results = [f.result() for f in futures]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for c in run.clients:
            c.close()
    rows = [{k: v for k, v in r.items() if k != "turns"} for r in results]
    tasks = {}
    for task in TASKS:
        slug = task["slug"]
        group = [r for r in rows if r["task"] == slug]
        tasks[slug] = dict(
            episodes=group, starts=len(group), successes=sum(r["success"] for r in group)
        )
    summary = dict(
        teacher=run.teacher,
        split="practice",
        tasks=tasks,
        protocol="Assisted continuation at earliest accepted Tier C turn per failure",
        starts=len(rows),
        successes=sum(r["success"] for r in rows),
        accepted_corrections=sum(len(r["accepted_turns"]) for r in rows),
        new_teacher_queries=sum(r["new_teacher_queries"] for r in rows),
    )
    save_json(run.root / "summary.json", summary)
    print("Assisted recoveries", summary["successes"], "/", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8012")
    args = parser.parse_args()
    evaluate(Path.cwd(), args.out.resolve(), args.url)
