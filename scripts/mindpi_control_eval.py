"""Lock all five-task policies before opening any of the 250 new report episodes."""

import argparse
import shutil
from pathlib import Path

from mindpi_control import NEW_SEEDS
from mindpi_poster_pools import SPLITS
from mindpi_poster_prepare import digest, read
from mindpi_poster_rollouts import Rollouts
from run_mindpi_multitask_opd import TASKS, save_json
from run_mindpi_poster import load

ARMS = ("opd", "demos", "weighted", "warm", "eight", "opd_fixed", "weighted_fixed", "demos_fixed")
FIXED = "r2_u1600_s7"


def locked_paths(root, original, task):
    slug = task["slug"]
    pinned = read(root / "plan.json")["tasks"][slug]
    assert len(pinned) == 2
    paths = {"warm": original / slug / "warm.pt", "eight": root / "scale" / slug / "eight.pt"}
    for arm, folder in [
        ("opd", original),
        ("demos", root / "demos"),
        ("weighted", root / "weighted"),
    ]:
        decisions = read(folder / "decisions2.json")[slug]
        d = folder / slug
        winner = d / (decisions["deployed"] + ".pt")
        assert digest(winner) == decisions["deployed_sha256"]
        paths[arm] = winner
        paths[arm + "_fixed"] = d / (FIXED + ".pt")
        assert digest(paths[arm + "_fixed"]) == decisions["training"][FIXED]["sha256"]
        for r in (1, 2):
            pool = load(d / f"pool{r}.pt")
            assert len(pool["rows"]) == pinned[r - 1]["cumulative"]
            if arm != "opd":
                assert set(pool["origins"]) == {"demo"}
                assert all(rec["source"] == "demo" for rec in pool["rows"])
            for updates, seed in [(400, 7), (400, 11), (1600, 7)]:
                tag = f"r{r}_u{updates}_s{seed}"
                ref = load(original / slug / (tag + ".pt"))
                payload = load(d / (tag + ".pt"))
                meta = payload["training"]
                assert meta["states"] == len(pool["rows"]) and meta["objective"] == "nll"
                assert (meta["updates"], meta["seed"]) == (updates, seed)
                for k in ("encoder_manifest", "config", "action_stats", "calibration_metadata"):
                    assert ref[k] == payload[k]
                if arm == "weighted":
                    assert meta["replay_weights"] == ref["training"]["replay_weights"]
                elif arm == "demos":
                    assert len(set(meta["replay_weights"])) == 1
    return paths


def lock(out):
    original = out.parent / "mindpi-poster-20261211"
    locked = out / "locked"
    locked.mkdir(exist_ok=True)
    if (locked / "manifest.json").exists():
        raise ValueError("Existing lock must not be replaced")
    fresh = read(out / "fresh/verified.json")
    shutil.copy2(original / "encoder.json", locked / "encoder.json")
    shutil.copytree(out / "fresh/pools", locked / "pools", dirs_exist_ok=True)
    assert read(out / "plan.json")["confirm"] == NEW_SEEDS
    assert set(fresh) == {t["slug"] for t in TASKS}
    entries = {}
    jobs = []
    for t in TASKS:
        slug = t["slug"]
        folder = locked / slug
        folder.mkdir(exist_ok=True)
        inputs = locked / "pools" / (slug + "_confirm.npy")
        assert fresh[slug]["seeds"] == NEW_SEEDS and digest(inputs) == fresh[slug]["sha256"]
        paths = locked_paths(out, original, t)
        canonical = {}
        entries[slug] = {}
        for arm in ARMS:
            path = paths[arm]
            sha = digest(path)
            tag = canonical.setdefault(sha, arm)
            train = load(path)["training"]
            entries[slug][arm] = dict(
                file=tag,
                checkpoint=path.stem,
                sha256=sha,
                labels=train["states"],
                corrections=train["corrections"],
                seed=train["seed"],
                updates=train["updates"],
            )
            if tag == arm:
                shutil.copy2(path, folder / (tag + ".pt"))
    # Each distinct head runs exactly once per layout. Schedule both primary arms first.
    for arm in ARMS:
        for slug in entries:
            if entries[slug][arm]["file"] == arm:
                jobs.append(dict(task=slug, arm=arm))
    save_json(locked / "manifest.json", dict(arms=entries, jobs=jobs, seeds=NEW_SEEDS))
    print("Locked", len(jobs), "unique policies", 50 * len(jobs), "episodes", flush=True)


def evaluate(out, worker):
    locked = out / "locked"
    manifest = read(locked / "manifest.json")
    assert manifest["seeds"] == NEW_SEEDS
    SPLITS["confirm"] = NEW_SEEDS
    tasks = {t["slug"]: t for t in TASKS}
    runner = Rollouts(Path.cwd(), locked, workers=6 if worker == 0 else 8)
    try:
        # Free one GPU model early so the teacher reference can run alongside worker 1.
        jobs = manifest["jobs"]
        cutoff = max(10, len(jobs) // 3) * 2
        queue = jobs if worker is None else jobs[:cutoff][worker::2]
        if worker == 1:
            queue.extend(jobs[cutoff:])
        for job in queue:
            slug, arm = job["task"], job["arm"]
            assert digest(locked / slug / (arm + ".pt")) == manifest["arms"][slug][arm]["sha256"]
            summary = runner.evaluate(tasks[slug], arm, "confirm", "confirm")
            assert len({r["first_input"] for r in summary["episodes"]}) == 50
    finally:
        runner.close()
    print("Complete worker", worker, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("out", type=Path)
    args.add_argument("action", choices=["lock", "0", "1", "serial"])
    a = args.parse_args()
    if a.action == "lock":
        lock(a.out.resolve())
    else:
        evaluate(a.out.resolve(), None if a.action == "serial" else int(a.action))
