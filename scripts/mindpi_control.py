"""Poster control: replace student-state labels by archived MindPI demo labels.

No live teacher. Keep the exact initial data, successful Tier D trajectories,
round budgets, calibration and candidate training schedule. Labels are sampled
from the archive by a fixed rule without access to evaluation outcomes.
"""

import argparse
import shutil
from pathlib import Path

import torch
from mindpi_poster_pools import CANDIDATES, SPLITS
from mindpi_poster_prepare import digest, encoder_for, read, refit, targets
from mindpi_poster_rollouts import Rollouts
from native_vlm_features import input_sha256, load_archived_observation, native_observation
from run_mindpi_multitask_opd import TASKS, save_json
from run_mindpi_poster import decide, load, report

NEW_SEEDS = list(range(10000, 10050))


def midpoints(remaining, count):
    """Equal-bin midpoints in temporal order without replacement."""
    if not 0 <= count <= len(remaining):
        raise ValueError("Insufficient disjoint teacher labels")
    return [remaining[(2 * i + 1) * len(remaining) // (2 * count)] for i in range(count)]


def specification(out, original, archive):
    entries = {}
    summary = read(archive / "demos/summary.json")
    for task in TASKS:
        slug = task["slug"]
        d = original / slug
        episodes = summary["tasks"][slug]["episodes"]
        assert [r["case"]["scene_seed"] for r in episodes] == list(range(5000, 5008))
        assert all(r["success"] and r["case"]["split"] == "train" for r in episodes)
        spare = [
            (r["case"]["scene_seed"], q) for r in episodes[2:] for q in range(r["teacher_queries"])
        ]
        previous = load(d / "pool0.pt")
        entries[slug] = []
        for rnd in (1, 2):
            p = d / f"pool{rnd}.pt"
            pool = load(p)
            assert pool["rows"][: len(previous["rows"])] == previous["rows"]
            slots = [
                i
                for i, o in enumerate(pool["origins"])
                if o == "correction" and i >= len(previous["origins"])
            ]
            chosen = midpoints(spare, len(slots))
            spare = [item for item in spare if item not in chosen]
            entries[slug].append(
                dict(
                    round=rnd,
                    pool_sha256=digest(p),
                    cumulative=len(pool["x"]),
                    replacements=[
                        dict(slot=i, seed=s, turn=q)
                        for i, (s, q) in zip(slots, chosen, strict=True)
                    ],
                )
            )
            previous = pool
    plan = dict(
        tasks=entries,
        candidates=CANDIDATES,
        gate=SPLITS["gate"],
        exploratory=SPLITS["report"],
        confirm=NEW_SEEDS,
        primary="OPD vs uniform demos, independently gated final heads, 250 fresh pairs",
        inference="paired by task and seed, resample and sign-flip whole numeric seed clusters",
        sampling=("Per round take midpoints of equal bins in remaining demo queries "
                  "sorted by seed and turn"),
        weighting="demos: uniform. weighted: same slot weights as OPD (2:1).",
        fixed="Final cumulative pools, fresh 1600 updates seed 7, no gate",
        scale="Eight full train demos, 400 updates seed 7, same calibration as two",
        cost="Match rows used in training and K=2 draws. Archive collection cost differs.",
    )
    save_json(out / "plan.json", plan)
    return plan


def materialize(root, original, slug):
    dest = root / slug
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(original / slug / "warm.pt", dest / "warm.pt")
    for split in ["gate", "report"]:
        dest_warm = dest / split / "warm"
        dest_warm.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original / slug / split / "warm/summary.json", dest_warm / "summary.json")
    return dest


def prepare(pc, out, original, archive):
    torch.set_num_threads(1)
    plan = specification(out, original, archive)
    teacher = read(archive / "demos/teacher.json")
    for k in ["model_revision", "backbone_revision", "action_space", "statistics", "preparation"]:
        assert teacher[k] == read(original / "server/teacher/model.json")[k]
    model = encoder_for(pc)
    assert model.manifest == read(original / "encoder.json")
    print("CUDA", torch.cuda.get_device_name(0), model.manifest["model_id"], flush=True)
    for arm in ["demos", "weighted"]:
        dst = out / arm
        dst.mkdir(exist_ok=True)
        shutil.copy2(original / "encoder.json", dst / "encoder.json")
        shutil.copytree(original / "pools", dst / "pools", dirs_exist_ok=True)
    info = {}
    for t in TASKS:
        slug = t["slug"]
        base = original / slug
        warm = load(base / "pool0.pt")
        assert warm["stats"] == teacher["statistics"]
        assert warm["manifest"] == model.manifest
        # Encode all six new full TRAIN demonstrations once, including those for the scaling check.
        episodes = read(archive / "demos/summary.json")["tasks"][slug]["episodes"]
        extras = {}
        for ep in episodes[2:]:
            seed = ep["case"]["scene_seed"]
            for turn in range(ep["teacher_queries"]):
                p = archive / f"demos/{slug}/seed-{seed}/query-{turn:03d}"
                obs = native_observation(load_archived_observation(p / "observation.json"))
                reply = read(p / "teacher-draws.json")
                row = dict(
                    source="demo",
                    seed=seed,
                    turn=turn,
                    input_sha256=input_sha256(obs),
                    request_id=reply["request_id"],
                )
                extras[(seed, turn)] = (
                    torch.tensor(model.encode(obs), dtype=torch.float32),
                    targets(reply, teacher),
                    row,
                )
        eight = dict(warm)
        for name, i in [("x", 0), ("y", 1)]:
            eight[name] = torch.cat([warm[name], torch.stack([v[i] for v in extras.values()])])
        eight["rows"] = warm["rows"] + [v[2] for v in extras.values()]
        eight["origins"] = ["demo"] * len(eight["rows"])
        d8 = out / "scale" / slug
        d8.mkdir(parents=True, exist_ok=True)
        torch.save(eight, d8 / "eight_pool.pt")
        info[slug] = refit(d8 / "eight.pt", eight, 400, 7)
        dirs = {a: materialize(out / a, original, slug) for a in ("demos", "weighted")}
        replacements = []
        counts = []
        for stage in plan["tasks"][slug]:
            rnd = stage["round"]
            path = base / f"pool{rnd}.pt"
            assert digest(path) == stage["pool_sha256"]
            source = load(path)
            replacements.extend(stage["replacements"])
            replaced = {r["slot"] for r in replacements}
            assert replaced == {i for i, o in enumerate(source["origins"]) if o == "correction"}
            assert len(replaced) == len(replacements)
            shared = {r["input_sha256"] for r in source["rows"]}
            fresh = set()
            control = dict(
                source,
                x=source["x"].clone(),
                y=source["y"].clone(),
                rows=list(source["rows"]),
                origins=["demo"] * len(source["rows"]),
            )
            for r in replacements:
                i = r["slot"]
                x, y, row = extras[r["seed"], r["turn"]]
                key = row["input_sha256"]
                assert key not in shared and key not in fresh
                fresh.add(key)
                control["x"][i], control["y"][i], control["rows"][i] = x, y, row
            assert all(r["source"] == "demo" for r in control["rows"])
            assert len(set(r["input_sha256"] for r in control["rows"])) == len(shared)
            assert control["y"].shape == source["y"].shape == (stage["cumulative"], 2, 16, 7)
            counts.append((len(control["rows"]), len(replacements)))
            torch.save(control, dirs["demos"] / path.name)
            # A replay group controls sampling only. Preserve true provenance in rows/origins.
            torch.save(dict(control, replay_groups=source["origins"]), dirs["weighted"] / path.name)
        print(slug, counts, "full eight", len(eight["x"]), flush=True)
    save_json(out / "scale.json", info)


def gated(pc, out, original, arm):
    root = out / arm
    assert (out / "scale.json").exists()
    controller = Rollouts(pc, root, workers=5 if arm == "weighted" else 8)
    try:
        prev = {t["slug"]: "warm" for t in TASKS}
        for rnd in [1, 2]:
            decisions = {}
            for task in TASKS:
                slug = task["slug"]
                d = root / slug
                marker = d / f"pool{rnd}.pt"
                meta = dict(
                    added=len(load(marker)["x"])
                    - len(load(original / slug / f"pool{rnd - 1}.pt")["x"]),
                    pool_sha256=digest(marker),
                )
                result = decide(controller, task, rnd, prev[slug], meta)
                decisions[slug] = result
                prev[slug] = result["deployed"]
            save_json(root / f"decisions{rnd}.json", decisions)
        report(controller)
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["prepare", "demos", "weighted"])
    args = parser.parse_args()
    pc = Path.cwd()
    out = args.out.resolve()
    original = pc / "runs/mindpi-poster-20261211"
    archive = pc / "runs/mindpi-multitask-20261208"
    if args.mode == "prepare":
        prepare(pc, out, original, archive)
    else:
        gated(pc, out, original, args.mode)
    print("Complete", args.mode, flush=True)


if __name__ == "__main__":
    main()
