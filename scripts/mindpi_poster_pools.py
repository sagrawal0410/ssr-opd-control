"""Preallocate and verify the practice, deployment gate and report layouts."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from run_mindpi_multitask_opd import ROOT, TASKS, save_json
from smolvla_libero_baseline import simulator_environment

SPLITS = dict(
    practice=list(range(9100, 9108)), gate=list(range(9300, 9320)), report=list(range(9400, 9420))
)
CANDIDATES = [(400, 7), (400, 11), (1600, 7)]
SIM_CODE = """
from ssr_opd.robot_sim import make_fresh_starts
import sys, numpy as np, json
s, t, seeds, path = sys.argv[1:]
np.save(path, make_fresh_starts(s, int(t), json.loads(seeds)))
"""


def generate(pc, out, archive, replication):
    pools = out / "pools"
    pools.mkdir(parents=True, exist_ok=True)
    sim = str(pc / "external/pear-work/envs/libero/bin/python")
    env = simulator_environment(
        dict(native_python=sim, pear_root=str(pc / "external/pear"), repository_root=str(ROOT))
    )
    design = dict(
        tasks=TASKS,
        splits=SPLITS,
        rounds=2,
        demo_budgets=[3, 2],
        warmstart=dict(train=[5000, 5001], updates=400, seed=7),
        candidates=CANDIDATES,
        deploy_gain=2,
        teacher_draws=2,
        objective="NLL",
        student="2.2b",
        selection="gate only, paired by seed",
        primary="deployed R2 vs warmstart on separate report, 20 per task",
    )
    design_file = out / "design.json"
    if design_file.exists() and json.loads(design_file.read_text()) != json.loads(
        json.dumps(design)
    ):
        raise ValueError("Existing design differs")
    save_json(design_file, design)

    def make(t):
        slug = t["slug"]
        seeds = sum(SPLITS.values(), [])
        path = pools / f"{slug}_combined.npy"
        if not path.exists():
            subprocess.run(
                [sim, "-c", SIM_CODE, t["suite"], str(t["task_id"]), json.dumps(seeds), str(path)],
                env=env,
                check=True,
                timeout=360,
            )
        new = np.load(path, allow_pickle=False)
        prior = [archive / "pools" / f"{slug}_{k}.npy" for k in ("train", "practice", "eval")]
        prior.append(replication / "pools" / f"{slug}_replication.npy")
        old = []
        for prev in prior:
            meta = json.loads(prev.with_suffix(".json").read_text())
            assert not set(meta["seeds"]).intersection(seeds)
            old.extend(np.load(prev, allow_pickle=False))
        rows = np.vstack([*old, *new])
        assert np.isfinite(rows).all() and len(np.unique(rows, axis=0)) == len(rows) == 84
        i = 0
        for split, seq in SPLITS.items():
            dest = pools / f"{slug}_{split}.npy"
            np.save(dest, new[i : i + len(seq)])
            i += len(seq)
            save_json(
                dest.with_suffix(".json"),
                dict(
                    t,
                    split=split,
                    first_start=1000,
                    seeds=seq,
                    count=len(seq),
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                    state_dim=new.shape[1],
                    distinct_rows_including_previous=len(rows),
                ),
            )
        print(slug, "verified distinct", len(rows), flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(make, TASKS))


if __name__ == "__main__":
    import sys

    generate(Path.cwd(), *[Path(p).resolve() for p in sys.argv[1:]])
