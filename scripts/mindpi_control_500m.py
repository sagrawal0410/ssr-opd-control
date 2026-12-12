"""Archived 500M comparison. Run from the 4090 checkout with an output path and mse or nll.

Replace each student-state correction with a teacher-visited TRAIN row.
The budget counts rows used for fitting, not the cost of collecting the archive.
MSE uses draw zero for the arm and gripper. No live teacher, selection or gate.
"""

import csv
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from mindpi_control import midpoints
from mindpi_control_stats import _cluster_stats, _paired
from mindpi_poster_prepare import digest, read
from mindpi_poster_rollouts import Rollouts
from native_vlm_features import NativeFrozenVLMEncoder
from run_mindpi_multitask_opd import TASKS, cases_for_task, save_json

from ssr_opd.native_chunk import (
    fit_feature_calibration,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_head,
)

PC = Path.cwd()
SRC = PC / "runs/mindpi-multitask-20261208"
LOW = SRC / "lowdata_2demo_opd"
REVIEW = PC / "runs/mindpi-review-20261211"


class SmallRollouts(Rollouts):
    """Use the same fast PosterClient workers with the archived 500M encoder."""

    def __init__(self, out):
        self.model = NativeFrozenVLMEncoder(
            PC / "external/smolvlm2-500m-video-4cde9d2", model="500m", device="cuda"
        )
        self.out, self.cache, self.clients = out, {}, []
        self.lock, self.local = threading.Lock(), threading.local()
        self.sim = str(PC / "external/pear-work/envs/libero/bin/python")
        self.pear = str(PC / "external/pear")
        self.pool = ThreadPoolExecutor(max_workers=2)


def control(out, task, manifest, objective):
    slug = task["slug"]
    warm, own = read(LOW / "lowdata_report.json")["tasks"][slug]["branches"][objective]
    n, k = own["demo_states"], own["corr_states"]
    practice = LOW / slug / f"practice_{objective}_r0"
    cases = cases_for_task(SRC / "pools", task, "practice")
    assert [c["scene_seed"] for c in cases] == list(range(7000, 7008))
    for case in cases:
        folder = practice / f"seed-{case['scene_seed']}"
        row = read(folder / "result.json")
        assert row["case"] == case
        assert len(list(folder.glob("opd-state-*/observation.json"))) == 3 * (not row["success"])
    assert k == warm["new_opd_states"] == 3 * (8 - warm["practice_successes"])
    assert k == len(list(practice.glob("seed-*/opd-state-*/observation.json")))
    checks = read(REVIEW / "checkpoints.json")
    for tag in [objective + "_r0", objective + "_r1"] if k else [objective + "_r0"]:
        path = LOW / slug / f"{tag}.pt"
        assert digest(path) == checks[f"{slug}/{tag}"]["sha256"]
        head, payload = load_native_checkpoint(path)
        assert payload["encoder_manifest"] == manifest
        ref = payload["training"]
        assert (ref["objective"], ref["updates"], ref["seed"]) == (objective, 2000, 7)
    assert (ref["demos"], ref["corrections"]) == (n, k)
    meta = dict(warm_rows=n, replaced=k, practice_successes=warm["practice_successes"])
    if not k:
        assert own["note"] == "no_practice_failures"
        return None, dict(meta, sha256=digest(path), reused_warm=True)

    episodes = read(SRC / "demos/summary.json")["tasks"][slug]["episodes"]
    assert [e["case"]["scene_seed"] for e in episodes] == list(range(5000, 5008))
    assert all(e["success"] and e["case"]["split"] == "train" for e in episodes)
    labels = [(e["case"]["scene_seed"], q) for e in episodes for q in range(e["teacher_queries"])]
    data = torch.load(
        SRC / "student_stage" / slug / "demo_dataset.pt", weights_only=True, map_location="cpu"
    )
    assert data["encoder_manifest"] == manifest and data["action_stats"] == payload["action_stats"]
    x, y = data["X_demo"], data["Y_demo"]
    assert len(labels) == len(x) == len(y) and labels[n] == (5002, 0)
    cal = fit_feature_calibration(x[:n])
    for key in ("mean", "scale"):
        assert torch.equal(cal[key], getattr(head, "feature_" + key))
    extra = midpoints(range(n, len(labels)), k)
    indices = list(range(n)) + extra
    for i in indices:
        seed, q = labels[i]
        raw = read(SRC / f"demos/{slug}/seed-{seed}/query-{q:03d}/teacher-draws.json")
        assert torch.equal(y[i], torch.tensor([r["native_actions"] for r in raw["draws"]]))
    if objective == "nll":
        path = REVIEW / "control" / (slug + ".pt")
        fitted, proof = load_native_checkpoint(path)
        assert proof["encoder_manifest"] == manifest
        assert proof["training"]["replay_weights"] == ref["replay_weights"]
        assert extra == read(REVIEW / "control/design.json")["tasks"][slug]["extra_indices"]
        return fitted.eval(), dict(meta, sha256=digest(path), additional=[labels[i] for i in extra])
    # 'correction' selects the archived replay weights only. Every label is a demo.
    fitted, info = train_native_head(
        x[indices],
        y[indices],
        origins=["demo"] * n + ["correction"] * k,
        action_stats=payload["action_stats"],
        calibration=cal,
        encoder_manifest=manifest,
        objective="mse",
        updates=2000,
        seed=7,
        batch_size=16,
        demo_to_correction=3.0,
    )
    for key in ("replay_weights", "lr", "batch_size", "weight_decay", "demo_to_correction"):
        assert info[key] == ref[key]
    info.update(
        demos=n + k, corrections=0, replay_group_two=k, additional_label_source="TRAIN demos"
    )
    path = out / f"{slug}.pt"
    save_native_checkpoint(path, fitted, encoder_manifest=manifest, training_metadata=info)
    return fitted.eval(), dict(meta, sha256=digest(path), additional=[labels[i] for i in extra])


def archived(case, tag):
    slug, seed = case["slug"], case["scene_seed"]
    if case["split"] == "eval":
        parent = LOW / slug / f"eval_{tag}"
    else:
        parent = REVIEW / "replication" / slug / tag / str(5 * ((seed - 8100) // 5))
    r = read(parent / f"seed-{seed}/result.json")
    assert (
        dict(r["case"], record_video=False) == case
        and r["student_queries"] == (r["native_steps"] + 15) // 16
    )
    return r


def summarize(rows):
    result = {k: sum(r[k] for r in rows) for k in ("warm", "opd", "demos")}
    result["n"] = len(rows)
    for a, b in (("opd", "demos"), ("opd", "warm"), ("demos", "warm")):
        stats = _paired([(r[a], r[b]) for r in rows])
        diffs = [
            sum(r[a] - r[b] for r in rows if r["seed"] == s) for s in {r["seed"] for r in rows}
        ]
        stats.update(_cluster_stats(diffs, len(rows)))
        result[f"{a}_vs_{b}"] = stats
    return result


def main(out, objective):
    assert objective in {"mse", "nll"}
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    runner = SmallRollouts(out)
    rows = []
    try:
        heads, plans = {}, {}
        for t in TASKS:
            slug = t["slug"]
            heads[slug], plans[slug] = control(out, t, runner.model.manifest, objective)
        assert sum(p["replaced"] for p in plans.values()) == (45 if objective == "mse" else 48)
        save_json(
            out / "design.json",
            dict(objective=objective, tasks=plans, encoder=runner.model.manifest),
        )
        for split, root, start in [("eval", SRC, 6000), ("replication", REVIEW, 8100)]:
            for t in TASKS:
                slug = t["slug"]
                cases = cases_for_task(root / "pools", t, split)
                assert [c["scene_seed"] for c in cases] == list(range(start, start + 10))
                pool = Path(cases[0]["fresh_starts"])
                sha = digest(pool)
                assert read(pool.with_suffix(".json"))["sha256"] == sha
                head = heads[slug]
                jobs = [
                    runner.pool.submit(
                        runner.run_one, c, out / slug / split, head, plans[slug]["sha256"], sha
                    )
                    for c in cases
                    if head
                ]
                for i, case in enumerate(cases):
                    warm = archived(case, objective + "_r0")
                    own = archived(case, objective + "_r1") if head else warm
                    demo = jobs[i].result() if head else warm
                    if head:
                        assert demo["seed"] == case["scene_seed"] and demo["teacher_queries"] == 0
                    row = dict(task=slug, split=split, seed=case["scene_seed"])
                    for arm, r in [("warm", warm), ("opd", own), ("demos", demo)]:
                        row[arm], row[arm + "_steps"] = int(r["success"]), r["native_steps"]
                    rows.append(row)
                print(split, slug, "demos", sum(r["demos"] for r in rows[-10:]), flush=True)
    finally:
        runner.close()
    assert len({(r["task"], r["seed"]) for r in rows}) == len(rows) == 100
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = {"combined": summarize(rows)}
    for split in ("eval", "replication"):
        subset = [r for r in rows if r["split"] == split]
        result[split] = summarize(subset)
        result[split]["tasks"] = {
            slug: summarize([r for r in subset if r["task"] == slug]) for slug in plans
        }
    expected = [(26, 29), (29, 28)] if objective == "mse" else [(28, 40), (26, 35)]
    assert [(result[s]["warm"], result[s]["opd"]) for s in ("eval", "replication")] == expected
    if objective == "nll":
        assert result["replication"]["demos"] == 31
    save_json(out / "summary.json", result)
    print(result["combined"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
