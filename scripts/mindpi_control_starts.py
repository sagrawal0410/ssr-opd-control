"""Reserve independent LIBERO confirmation layouts on CPU, before scoring any head.

From the robotics project root, run with the output directory as the only argument.
The JSON and NumPy pools are directly consumable by cases_for_task(..., "confirm").
"""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mindpi_poster_pools import SIM_CODE, SPLITS
from run_mindpi_multitask_opd import ROOT, TASKS, save_json
from smolvla_libero_baseline import simulator_environment

SEEDS = list(range(10000, 10050))
PREVIOUS = {
    "mindpi-multitask-20261208": {
        "train": list(range(5000, 5008)),
        "practice": list(range(7000, 7008)),
        "eval": list(range(6000, 6010)),
    },
    "mindpi-review-20261211": {"replication": list(range(8100, 8110))},
    "mindpi-poster-20261211": {k: SPLITS[k] for k in ("practice", "gate", "report")},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_rows(pc, task):
    rows, seen, hashes = [], set(SEEDS), {}
    for run, splits in PREVIOUS.items():
        for split, seeds in splits.items():
            p = pc / "runs" / run / "pools" / f"{task['slug']}_{split}.npy"
            meta = json.loads(p.with_suffix(".json").read_text())
            data = np.load(p, allow_pickle=False)
            if (
                meta["seeds"] != seeds
                or seen.intersection(seeds)
                or len(data) != len(seeds)
                or meta["sha256"] != sha(p)
                or meta["split"] != split
                or any(meta[k] != task[k] for k in ("suite", "task_id", "slug"))
            ):
                raise ValueError(f"Inconsistent or overlapping previous pool {p}")
            rows.append(data)
            hashes[f"{run}/{split}"] = meta["sha256"]
            seen.update(seeds)
    return rows, hashes


def generate(pc, out):
    dest = out / "pools"
    dest.mkdir(exist_ok=True, parents=True)
    sim = str(pc / "external/pear-work/envs/libero/bin/python")
    env = simulator_environment(
        dict(native_python=sim, pear_root=str(pc / "external/pear"), repository_root=str(ROOT))
    )
    design = dict(split="confirm", seeds=SEEDS, tasks=TASKS, previous=PREVIOUS)
    plan = out / "layout-plan.json"
    if plan.exists() and json.loads(plan.read_text()) != design:
        raise ValueError("Output contains a different confirmation plan")
    save_json(plan, design)

    def make(task):
        old, hashes = prior_rows(pc, task)
        path = dest / f"{task['slug']}_confirm.npy"
        meta = path.with_suffix(".json")
        work = path.with_suffix(".partial.npy")
        if meta.exists():
            if json.loads(meta.read_text())["sha256"] != sha(path):
                raise ValueError(f"Existing layout digest mismatch {path}")
        else:
            subprocess.run(
                [
                    sim,
                    "-c",
                    SIM_CODE,
                    task["suite"],
                    str(task["task_id"]),
                    json.dumps(SEEDS),
                    str(work),
                ],
                check=True,
                env=env,
                timeout=480,
            )
        new = np.load(path if meta.exists() else work, allow_pickle=False)
        all_states = np.vstack([*old, new])
        distinct = len(np.unique(all_states, axis=0))
        if (
            len(new) != len(SEEDS)
            or distinct != len(all_states)
            or distinct != 134
            or not np.isfinite(all_states).all()
        ):
            raise ValueError(f"Nonfinite or duplicate initial state for {task['slug']}")
        if not meta.exists():
            work.replace(path)
        proof = dict(
            task,
            split="confirm",
            first_start=1000,
            seeds=SEEDS,
            count=len(new),
            sha256=sha(path),
            state_dim=new.shape[1],
            previous_sha256=hashes,
            distinct_rows_including_previous=distinct,
        )
        if meta.exists() and json.loads(meta.read_text()) != proof:
            raise ValueError(f"Existing layout metadata mismatch {path}")
        save_json(meta, proof)
        print(
            task["slug"], distinct, "distinct including prior starts", proof["sha256"], flush=True
        )
        return proof

    with ThreadPoolExecutor(max_workers=4) as pool:
        proofs = list(pool.map(make, TASKS))
    save_json(out / "verified.json", {r["slug"]: r for r in proofs})


if __name__ == "__main__":
    generate(Path.cwd(), Path(sys.argv[1]).resolve())
