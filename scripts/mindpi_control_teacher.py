"""Evaluate standalone MindPI on the 250 locked confirmation layouts.

Run from the 4090 project root with OUT pointing at the control experiment.
Only the loopback teacher service performs inference. No observation images,
actions or feature tensors are exported by this evaluator. Results are separate
from all training pools and deployment decisions.
"""

import argparse
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from mindpi_poster_prepare import digest, read, targets
from mindpi_poster_sim import PosterClient
from native_vlm_features import input_sha256, native_observation
from qualify_mindpi_teacher import BACKBONE_REVISION, MODEL_ID, MODEL_REVISION, SOURCE_REVISION
from run_mindpi_multitask_opd import (
    ACTION_SPACE,
    CHUNK,
    TASKS,
    cases_for_task,
    http_json,
    save_json,
)

SEEDS = list(range(10000, 10050))


def draw_seeds(slug, seed, turn):
    """Identical sampling on retry, independent of worker and server ordering."""
    key = f"mindpi-confirm-v1/{slug}/{seed}/{turn}".encode()
    first = int.from_bytes(hashlib.sha256(key).digest()[:6], "big") * 2
    return [first, first + 1]


def pinned_teacher(url, original):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or not parsed.port
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use http://127.0.0.1:PORT for the local MindPI server")
    health = http_json(url + "/health", 30)
    archived = read(original / "server/teacher/model.json")
    required = dict(
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        backbone_revision=BACKBONE_REVISION,
        source_revision=SOURCE_REVISION,
        action_space=ACTION_SPACE,
        chunk_steps=CHUNK,
        samples_per_observation=2,
        unnorm_key="franka",
        action_head_dtype="torch.float32",
        backbone_dtype="torch.bfloat16",
    )
    for key, value in required.items():
        if health[key] != value or archived[key] != value:
            raise ValueError(f"Teacher mismatch: {key}")
    for key in ("statistics", "preparation"):
        if health[key] != archived[key]:
            raise ValueError(f"Teacher mismatch: {key}")
    return required


def checked_cases(out, task):
    slug = task["slug"]
    pools = out / "fresh/pools"
    path = pools / f"{slug}_confirm.npy"
    proof = read(out / "fresh/verified.json")[slug]
    if (
        proof != read(path.with_suffix(".json"))
        or proof["sha256"] != digest(path)
        or proof["seeds"] != SEEDS
        or proof["distinct_rows_including_previous"] != 134
        or proof["split"] != "confirm"
        or any(proof[k] != v for k, v in task.items())
    ):
        raise ValueError(f"Unverified confirmation pool: {slug}")
    return cases_for_task(pools, task, "confirm"), proof["sha256"]


def validated(result, case, sha):
    slug, seed = case["slug"], case["scene_seed"]
    turns = result["turns"]
    if (
        result["task"] != slug
        or result["seed"] != seed
        or result["split"] != "confirm"
        or result["pool_sha256"] != sha
        or result["model_revision"] != MODEL_REVISION
        or type(result["success"]) is not bool
        or len(result["first_input"]) != 64
        or not 0 < result["native_steps"] <= case["horizon"]
        or len(turns) != result["teacher_queries"]
        or len(turns) != (result["native_steps"] + CHUNK - 1) // CHUNK
    ):
        raise ValueError(f"Inconsistent teacher episode for {slug} {seed}")
    for i, turn in enumerate(turns):
        if (
            turn["turn"] != i
            or turn["draw_seeds"] != draw_seeds(slug, seed, i)
            or turn["k"] != 2
            or turn["executes_draw"] != 0
            or not turn["request_id"].startswith(f"confirm-{slug}-{seed}-{i}-")
        ):
            raise ValueError(f"Invalid teacher metadata at {slug} {seed} turn {i}")
    return {k: v for k, v in result.items() if k != "turns"}


class TeacherEvaluation:
    def __init__(self, pc, out, url):
        self.root = out / "teacher_eval"
        self.sim = str(pc / "external/pear-work/envs/libero/bin/python")
        self.pear = str(pc / "external/pear")
        self.url = url.rstrip("/")
        self.teacher = pinned_teacher(self.url, pc / "runs/mindpi-poster-20261211")
        self.lock = threading.Lock()
        self.local = threading.local()
        self.clients = []

    def client(self):
        if not hasattr(self.local, "sim"):
            log = self.root / "sim-logs" / f"{threading.get_ident()}.log"
            self.local.sim = PosterClient(self.sim, self.pear, log)
            self.clients.append(self.local.sim)
        return self.local.sim

    def episode(self, case, sha):
        slug, seed = case["slug"], case["scene_seed"]
        path = self.root / slug / str(seed)
        result_path = path / "result.json"
        if result_path.exists():
            return validated(read(result_path), case, sha)
        # An interrupted partial episode restarts from its original layout.
        # The nonce changes only the transport ID, never the two flow seeds.
        nonce = uuid4().hex
        sim = self.client()
        obs = sim.call(dict(command="reset", case=case, output=str(path)))
        if obs["pool_sha256"] != sha or obs["native_steps"] != 0:
            raise ValueError("Unexpected confirmation reset")
        initial = input_sha256(native_observation(obs))
        turns = []
        while not obs["done"]:
            i = len(turns)
            rid = f"confirm-{slug}-{seed}-{i}-{nonce}"
            seeds = draw_seeds(slug, seed, i)
            body = dict(
                request_id=rid,
                draw_seeds=seeds,
                instruction=obs["instruction"],
                images=obs["images"],
            )
            with self.lock:
                start = time.monotonic()
                reply = http_json(self.url + "/act", 180, body)
                latency = time.monotonic() - start
            if reply["request_id"] != rid or [d["seed"] for d in reply["draws"]] != seeds:
                raise ValueError(f"Mismatched MindPI reply for {rid}")
            chunks = targets(reply, self.teacher)
            turns.append(
                dict(
                    turn=i,
                    request_id=rid,
                    draw_seeds=seeds,
                    k=2,
                    executes_draw=0,
                    query_seconds=latency,
                )
            )
            actions = chunks[0, : case["horizon"] - obs["native_steps"]].tolist()
            obs = sim.call(dict(command="step", actions=actions))
        result = dict(
            task=slug,
            split="confirm",
            seed=seed,
            pool_sha256=sha,
            model_revision=MODEL_REVISION,
            first_input=initial,
            success=bool(obs["success"]),
            native_steps=obs["native_steps"],
            teacher_queries=len(turns),
            turns=turns,
        )
        row = validated(result, case, sha)
        save_json(result_path, result)
        return row


def evaluate(pc, out, url):
    # Refuse to reveal any confirmation performance before both selection arms lock.
    for root in (pc / "runs/mindpi-poster-20261211", out / "demos", out / "weighted"):
        decisions = read(root / "decisions2.json")
        if any(not decisions[t["slug"]]["deployed"] for t in TASKS):
            raise ValueError(f"Missing gate decisions in {root}")
    run = TeacherEvaluation(pc, out, url)
    tasks = {}
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        for task in TASKS:
            slug = task["slug"]
            cases, sha = checked_cases(out, task)
            jobs = [pool.submit(run.episode, c, sha) for c in cases]
            rows = [job.result() for job in jobs]
            if len(set(r["first_input"] for r in rows)) != len(SEEDS):
                raise ValueError(f"Duplicate confirmation observations in {slug}")
            summary = dict(
                task=slug,
                split="confirm",
                starts=len(rows),
                episodes=rows,
                successes=sum(r["success"] for r in rows),
                teacher_queries=sum(r["teacher_queries"] for r in rows),
            )
            save_json(run.root / slug / "summary.json", summary)
            tasks[slug] = summary
            print(slug, summary["successes"], "/", len(rows), flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for c in run.clients:
            c.close()
    result = dict(
        teacher=run.teacher,
        split="confirm",
        tasks=tasks,
        starts=sum(t["starts"] for t in tasks.values()),
        successes=sum(t["successes"] for t in tasks.values()),
        teacher_queries=sum(t["teacher_queries"] for t in tasks.values()),
    )
    save_json(run.root / "summary.json", result)
    print("MindPI confirm", result["successes"], "/", result["starts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8012")
    args = parser.parse_args()
    evaluate(Path.cwd(), args.out.resolve(), args.url)
