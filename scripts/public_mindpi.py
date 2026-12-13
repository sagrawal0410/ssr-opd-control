"""Refit the four student columns in Table 1 from the original TRAIN-only features."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .mindpi_poster_learning import fit
else:
    from mindpi_poster_learning import fit

from ssr_opd.native_chunk import (
    chunk_state_losses,
    fit_feature_calibration,
    load_native_checkpoint,
    save_native_checkpoint,
)

DATA = Path(__file__).resolve().parents[1] / "docs/assets/mindpi-control-20261211"
ARMS = ("warm", "demos", "weighted", "opd")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(archive, task, stages, policies, dim):
    """The two controls replace exactly the OPD slots in the published order."""
    x, y, extra_x, extra_y = (
        torch.from_numpy(archive[f"{task}_{key}"]) for key in ("x", "y", "extra_x", "extra_y")
    )
    n_warm = policies["warm"]["labels"]
    slots = [r["slot"] for stage in stages for r in stage["replacements"]]
    if (len(set(slots)) != len(slots) or any(i < n_warm or i >= len(x) for i in slots)
            or len(extra_x) != len(slots)):
        raise ValueError(f"Invalid correction slots for {task}")
    for features, targets, count in (
        (x, y, stages[-1]["cumulative"]), (extra_x, extra_y, len(slots))
    ):
        if (features.shape != (count, dim) or targets.shape != (count, 2, 16, 7)
                or not torch.isfinite(features).all() or not torch.isfinite(targets).all()
                or not (targets[..., 6].abs() == 1).all()):
            raise ValueError(f"Invalid training features or actions for {task}")

    calibration = fit_feature_calibration(x[:n_warm])
    demo_x, demo_y = x.clone(), y.clone()
    demo_x[slots], demo_y[slots] = extra_x, extra_y
    origins = ["demo"] * len(x)
    for slot in slots:
        origins[slot] = "correction"

    for arm in ARMS:
        spec = policies[arm]
        n = spec["labels"]
        if arm != "warm":
            allowed = {
                f"r{stage['round']}_u{spec['updates']}_s{spec['seed']}": stage["cumulative"]
                for stage in stages
            }
            if allowed.get(spec["checkpoint"]) != n:
                raise ValueError(f"Training pool mismatch for {task}/{arm}")
        control = arm in ("demos", "weighted")
        source = ["demo"] * n if control else origins[:n]
        if source.count("correction") != spec["corrections"]:
            raise ValueError(f"Correction count mismatch for {task}/{arm}")
        yield arm, dict(
            x=(demo_x if control else x)[:n],
            y=(demo_y if control else y)[:n],
            calibration=calibration, origins=source, seed=spec["seed"], updates=spec["updates"],
            replay_groups=origins[:n] if arm == "weighted" else None,
        )


def _fit_and_verify(path, inputs, metadata):
    head, training = fit(**inputs, stats=metadata["action_stats"])
    save_native_checkpoint(
        path, head, encoder_manifest=metadata["encoder"], training_metadata=training,
    )
    restored, _ = load_native_checkpoint(path)
    with torch.inference_mode():
        x = inputs["x"].cpu()
        actions = restored.deterministic_actions(x)
        torch.testing.assert_close(actions, head.cpu().deterministic_actions(x))
        labels = restored.normalizer.normalize(inputs["y"])
        nll = chunk_state_losses(restored(x), labels, "nll").mean()
        if not torch.isfinite(nll) or not torch.isfinite(actions).all():
            raise ValueError(f"Nonfinite predictions for {path}")
    return {k: training[k] for k in ("states", "corrections", "seed", "updates")} | {
        "training_nll": float(nll), "checkpoint": path.name,
    }


def run_mindpi(out: Path, *, device="cpu"):
    """Use the recorded gate choices. Never attach archived success to a new fit."""
    metadata = _read(DATA / "train.json")
    archive = DATA / "train.npz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("MindPI training archive checksum failed")
    policies = _read(DATA / "policies.json")
    tasks = _read(DATA / "plan.json")["tasks"]
    if len(tasks) != 5 or tasks.keys() != policies.keys():
        raise ValueError("Expected the five MindPI tasks")
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with np.load(archive, allow_pickle=False) as arrays:
        for i, (task, stages) in enumerate(tasks.items(), 1):
            results[task] = {}
            print(f"  [{i}/{len(tasks)}] {task}", end="", flush=True)
            pools = _inputs(
                arrays, task, stages, policies[task], metadata["encoder"]["feature_dim"]
            )
            for arm, inputs in pools:
                inputs["x"] = inputs["x"].to(device)
                result = _fit_and_verify(out / f"{task}-{arm}.pt", inputs, metadata)
                results[task][arm] = result
                print(f"  {arm} {result['states']} rows", end="", flush=True)
            print(flush=True)
    return results
