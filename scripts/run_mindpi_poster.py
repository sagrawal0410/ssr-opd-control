"""Run two rounds of the poster's P2 learning protocol with local MindPI and native chunks.

After mindpi_poster_pools, mindpi_poster_prepare and mindpi_poster_rollouts,
run from the 4090 project root. Use a separate report command after gate decisions
are fixed. The teacher is never consulted by a control, gate or report episode.
"""

import argparse
import hashlib
import time
from pathlib import Path

import torch
from mindpi_poster_learning import correction_capacity, gate, select
from mindpi_poster_pools import CANDIDATES, SPLITS
from mindpi_poster_prepare import digest, read, refit, targets
from mindpi_poster_rollouts import Rollouts
from native_vlm_features import input_sha256, native_observation
from run_mindpi_multitask_opd import TASKS, cases_for_task, http_json, save_json
from smolvla_libero_baseline import archive_observation

from ssr_opd.native_chunk import load_native_checkpoint


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def actual_rows(summary, split):
    rows = summary["episodes"]
    assert summary["split"] == split and [r["seed"] for r in rows] == SPLITS[split]
    assert all(r["teacher_queries"] == 0 and r["checkpoint"] == summary["checkpoint"] for r in rows)
    return rows


def paired(summary, incumbent, split):
    rows, ref = actual_rows(summary, split), actual_rows(incumbent, split)
    if [(r["pool_sha256"], r["first_input"]) for r in rows] != [
        (r["pool_sha256"], r["first_input"]) for r in ref
    ]:
        raise ValueError("Mismatch in initial observations on paired starts")
    return [r["success"] for r in rows]


def query(out, url, teacher, slug, rnd, seed, kind, turn, obs):
    """Stable identifiers also allow restart after completed requests without resampling."""
    assert seed in SPLITS["practice"] and kind in ("demo", "correction")
    name = f"poster-{slug}-r{rnd}-{kind}-{seed}-{turn}"
    s = int.from_bytes(hashlib.sha256(name.encode()).digest()[:6], "big") * 2
    folder = out / slug / f"labels{rnd}" / f"{kind}-{seed}" / f"q{turn:03d}"
    marker = folder / "response.json"
    key = input_sha256(native_observation(obs))
    if marker.exists():
        saved = read(marker)
        assert saved["input_sha256"] == key
        reply = saved["reply"]
    else:
        archive_observation(folder, obs)
        body = dict(
            request_id=name,
            draw_seeds=[s, s + 1],
            instruction=obs["instruction"],
            images=obs["images"],
        )
        reply = http_json(url + "/act", 180, body)
        save_json(marker, dict(input_sha256=key, reply=reply))
    assert reply["request_id"] == name and [d["seed"] for d in reply["draws"]] == [s, s + 1]
    info = dict(
        seed=seed,
        turn=turn,
        source=kind,
        request_id=name,
        input_sha256=key,
        mean_pair_l2=reply["mean_native_pair_l2"],
    )
    return targets(reply, teacher), info


def demonstration(runner, teacher, url, task, rnd, case, first_key):
    slug = task["slug"]
    seed = case["scene_seed"]
    path = runner.out / slug / f"labels{rnd}" / f"demo-{seed}"
    sim = runner.client()
    obs = sim.call(dict(command="reset", case=case, output=str(path)))
    assert input_sha256(native_observation(obs)) == first_key
    records = []
    while not obs["done"]:
        target, info = query(runner.out, url, teacher, slug, rnd, seed, "demo", len(records), obs)
        records.append((obs, target, info))
        actions = target[0, : case["horizon"] - obs["native_steps"]].tolist()
        obs = sim.call(dict(command="step", actions=actions))
    summary = dict(
        seed=seed,
        success=bool(obs["success"]),
        native_steps=obs["native_steps"],
        teacher_queries=len(records),
        accepted_states=len(records) if obs["success"] else 0,
    )
    save_json(path / "result.json", summary)
    print("Tier D", slug, rnd, summary, flush=True)
    accepted = []
    if obs["success"]:
        for record, target, info in records:
            feat, key = runner.encode(record)
            assert key == info["input_sha256"]
            accepted.append((feat, target, info))
    return summary, accepted


def collect(runner, teacher, url, task, rnd, incumbent, parent_pool, practice):
    out = runner.out
    slug = task["slug"]
    d = out / slug
    marker = d / f"collection{rnd}.json"
    if marker.exists():
        prev = read(marker)
        assert prev["incumbent"] == incumbent and prev["pool_sha256"] == digest(d / f"pool{rnd}.pt")
        return prev
    pool = load(d / f"pool{rnd - 1}.pt")
    head, payload = load_native_checkpoint(d / (incumbent + ".pt"))
    assert runner.model.manifest == pool["manifest"] == payload["encoder_manifest"]
    parent = load(d / f"pool{parent_pool}.pt")
    assert len(parent["x"]) == payload["training"]["states"]
    practice_rows = actual_rows(practice, "practice")
    assert practice["checkpoint"] == digest(d / (incumbent + ".pt"))
    visits = {
        r["seed"]: load(d / f"practice{rnd}" / incumbent / str(r["seed"]) / "visits.pt")
        for r in practice_rows
    }
    episodes = [
        dict(seed=r["seed"], success=r["success"], x=visits[r["seed"]]["x"]) for r in practice_rows
    ]
    nd = pool["origins"].count("demo")
    nc = pool["origins"].count("correction")
    selection = select(head, parent["x"], episodes, nd, nc, max_demos=3 if rnd == 1 else 2)
    save_json(d / f"requests{rnd}.json", selection)
    cases = {c["scene_seed"]: c for c in cases_for_task(out / "pools", task, "practice")}
    extra, demos, corrections = [], [], []
    for seed in selection["demos"]:
        summary, rows = demonstration(
            runner, teacher, url, task, rnd, cases[seed], visits[seed]["keys"][0]
        )
        demos.append(summary)
        extra.extend(rows)
    capacity = correction_capacity(nd + len(extra), nc)
    for pick in selection["corrections"][:capacity]:
        seed, turn = pick["seed"], pick["turn"]
        visited = visits[seed]
        y, info = query(
            out, url, teacher, slug, rnd, seed, "correction", turn, visited["observations"][turn]
        )
        assert info["input_sha256"] == visited["keys"][turn]
        extra.append((visited["x"][turn], y, info))
        corrections.append({**info, "score": pick["score"]})
    if extra:
        for key, idx in [("x", 0), ("y", 1)]:
            pool[key] = torch.cat([pool[key], torch.stack([r[idx] for r in extra])])
        pool["origins"].extend(r[2]["source"] for r in extra)
        pool["rows"].extend(r[2] for r in extra)
    n = len(pool["rows"])
    n_demo = pool["origins"].count("demo")
    assert n_demo * 4 >= 3 * n
    torch.save(pool, d / f"pool{rnd}.pt")
    meta = dict(
        task=slug,
        round=rnd,
        incumbent=incumbent,
        practice_success=practice["successes"],
        demos=demos,
        corrections=corrections,
        added=len(extra),
        total=n,
        demo_states=n_demo,
        unique_inputs=len({r["input_sha256"] for r in pool["rows"]}),
        correction_states=n - n_demo,
        demo_share=n_demo / n,
        pool_sha256=digest(d / f"pool{rnd}.pt"),
        guard_skips=len(selection["corrections"]) - len(corrections),
        queries=sum(e["teacher_queries"] for e in demos) + len(corrections),
    )
    save_json(marker, meta)
    print("Collection", slug, rnd, f"{n_demo} demo + {n - n_demo} correction rows", flush=True)
    return meta


def decide(runner, task, rnd, incumbent, collection):
    slug = task["slug"]
    d = runner.out / slug
    gate_file = d / f"decision{rnd}.json"
    if gate_file.exists():
        decision = read(gate_file)
        assert decision["incumbent"] == incumbent
        return decision
    current = read(d / "gate" / incumbent / "summary.json")
    assert current["checkpoint"] == digest(d / (incumbent + ".pt"))
    outcomes = paired(current, current, "gate")
    train, results = {}, {}
    if collection["added"]:
        pool = load(d / f"pool{rnd}.pt")
        for updates, seed in CANDIDATES:
            tag = f"r{rnd}_u{updates}_s{seed}"
            ckpt = d / (tag + ".pt")
            proof = ckpt.with_suffix(".json")
            if not proof.exists():
                meta = refit(ckpt, pool, updates, seed)
                save_json(proof, dict(**meta, pool_sha256=collection["pool_sha256"]))
            train[tag] = read(proof)
            assert train[tag]["sha256"] == digest(ckpt)
            assert train[tag]["pool_sha256"] == collection["pool_sha256"]
            result = runner.evaluate(task, tag, "gate", "gate")
            results[tag] = paired(result, current, "gate")
        decision = gate(outcomes, results)
    else:
        decision = dict(rule="No new labels", deploy=False, chosen=None, candidates=[])
    chosen = decision["chosen"] or incumbent
    score = sum(results[chosen]) if decision["deploy"] else sum(outcomes)
    decision.update(
        task=slug,
        round=rnd,
        incumbent=incumbent,
        incumbent_score=sum(outcomes),
        deployed=chosen,
        deployed_score=score,
        training=train,
        deployed_sha256=digest(d / (chosen + ".pt")),
    )
    save_json(gate_file, decision)
    print("Gate", slug, rnd, incumbent, sum(outcomes), "->", chosen, score, flush=True)
    return decision


def rounds(runner, url):
    out = runner.out
    teacher = read(out / "server/teacher/model.json")
    health = http_json(url + "/health", 30)
    assert all(
        health[k] == teacher[k] for k in ("model_revision", "statistics", "backbone_revision")
    )
    deployed = {t["slug"]: ["warm", 0] for t in TASKS}
    for rnd in (1, 2):
        collections = {}
        for task in TASKS:
            slug = task["slug"]
            tag, pool_id = deployed[slug]
            practice = runner.evaluate(task, tag, "practice", f"practice{rnd}")
            collections[slug] = collect(runner, teacher, url, task, rnd, tag, pool_id, practice)
        save_json(out / f"collections{rnd}.json", collections)
        decisions = {}
        for task in TASKS:
            slug = task["slug"]
            tag, pool_id = deployed[slug]
            result = decide(runner, task, rnd, tag, collections[slug])
            deployed[slug] = [result["deployed"], rnd if result["deploy"] else pool_id]
            decisions[slug] = result
        save_json(out / f"decisions{rnd}.json", decisions)


def report(runner):
    out = runner.out
    decisions = [read(out / f"decisions{r}.json") for r in (1, 2)]
    summary = {}
    for task in TASKS:
        slug = task["slug"]
        tags = ["warm"] + [r[slug]["deployed"] for r in decisions]
        assert decisions[1][slug]["incumbent"] == tags[1]
        for r, tag in zip(decisions, tags[1:]):
            assert r[slug]["deployed_sha256"] == digest(out / slug / (tag + ".pt"))
        evaluations = {
            tag: runner.evaluate(task, tag, "report", "report") for tag in dict.fromkeys(tags)
        }
        summary[slug] = dict(
            tags=tags,
            episodes=evaluations,
            scores=[sum(paired(evaluations[t], evaluations["warm"], "report")) for t in tags],
        )
        print("Report", slug, summary[slug]["scores"], flush=True)
    save_json(out / "report.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["rounds", "report"])
    parser.add_argument("--url", default="http://127.0.0.1:8012")
    args = parser.parse_args()
    out = args.out.resolve()
    for task in TASKS:
        assert read(out / task["slug"] / "gate/warm/summary.json")["starts"] == 20
    start = time.monotonic()
    runner = Rollouts(Path.cwd(), out)
    try:
        if args.stage == "rounds":
            rounds(runner, args.url)
        else:
            report(runner)
    finally:
        runner.close()
    print("Finished", args.stage, round(time.monotonic() - start, 1), "sec", flush=True)


if __name__ == "__main__":
    main()
