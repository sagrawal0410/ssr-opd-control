#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5,<3", "numpy>=1.26,<3", "pillow>=10", "httpx>=0.27,<1"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Refit three PEAR / SmolVLM2-500M heads on CPU and score held-out actions offline."""

import argparse
import json
from pathlib import Path

import torch

if __package__:
    from . import simple_opd_train as trainer
else:
    import simple_opd_train as trainer

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
BUDGETS = ASSETS / "multi-budget-opd"
POOLS = {
    "warm18": BUDGETS / "warm/500m-forward_kl-features.pt",
    "demos32": BUDGETS / "budget50/500m-off-policy-forward_kl-features.pt",
    "corrections32": BUDGETS / "budget50/500m-on-policy-forward_kl-features.pt",
}
EVAL_POOL = ASSETS / "handoff-rescue-opd/phase5a/500m-pool-features.pt"
TENSORS = ("features", "targets", "valid")
RECIPE = dict(
    objective="forward_kl", seed=7, lr=3e-4, min_lr=1e-5, batch_size=16,
    weight_decay=0.01, dropout=0.1, input_jitter_std=0.02, optimizer_kind="adamw",
    min_xyz_std=0.05, semantic_gain=0.3,
)


def load_splits():
    """Use only local tensors. Ignore original collection paths embedded in metadata."""
    pools = {k: torch.load(p, weights_only=True, map_location="cpu") for k, p in POOLS.items()}
    archive = torch.load(EVAL_POOL, weights_only=True, map_location="cpu")
    warm = pools["warm18"]
    for pool in [*pools.values(), archive]:
        if pool["encoder_manifest"] != warm["encoder_manifest"]:
            raise ValueError("Incompatible frozen encoder")
        if any(not torch.equal(pool[k][:18], warm[k]) for k in TENSORS):
            raise ValueError("Expected a shared 18-state warm start")
        if len(pool["rows"]) != len(pool["features"]):
            raise ValueError("Missing state metadata")

    # The archive also contains carried round-one rows. Score only round two.
    indices = [
        i for i, r in enumerate(archive["rows"])
        if r["trial_id"] in range(6, 10) and r["group"] == f"round2-object1-train{r['trial_id']}"
    ]
    test = {k: archive[k][indices] for k in TENSORS}
    test["rows"] = [archive["rows"][i] for i in indices]
    if (sorted(r["trial_id"] for r in test["rows"]) != sorted(list(range(6, 10)) * 5)
            or any(r["task_id"] != 1 or r["origin"] != "student_on_policy" for r in test["rows"])
            or test["valid"].sum() != 40):
        raise ValueError("Expected five two-draw states per evaluation start")
    for name, pool in pools.items():
        rows = pool["rows"]
        expected_origin = "student_on_policy" if name == "corrections32" else "demonstration"
        if (len(rows) != (18 if name == "warm18" else 32)
                or int(pool["valid"].sum()) != (28 if name == "warm18" else 56)
                or any(r["origin"] != "demonstration" for r in rows[:18])
                or any(r["origin"] != expected_origin for r in rows[18:])):
            raise ValueError(f"Unexpected training inputs for {name}")
        if any(r["task_id"] != 1 or r["trial_id"] not in range(6) for r in rows):
            raise ValueError(f"Unexpected task or overlapping evaluation start in {name}")
        combined = torch.cat((pool["features"], test["features"]))
        if len(combined.unique(dim=0)) != len(combined):
            raise ValueError(f"Duplicate feature row in {name} or evaluation data")
    return pools, test


@torch.inference_mode()
def score(head, test):
    from ssr_opd.pear import SCALE

    x, y, valid = (test[k] for k in TENSORS)
    pred = head.deterministic_action_tensor(x)[:, None]
    delta_cm = (pred[..., :3] - y[..., :3]) * torch.as_tensor(SCALE[:3])
    grip_match = pred[..., 6] == y[..., 6].sign()

    def per_state(values):
        return values.masked_fill(~valid, 0).sum(1) / valid.sum(1)

    metrics = {
        "nll": head.state_losses(x, y, valid),
        "xyz_error_cm": per_state(torch.linalg.vector_norm(delta_cm, dim=-1)),
        "gripper_agreement": per_state(grip_match.float()),
    }
    return {
        "mean": {k: float(v.mean()) for k, v in metrics.items()},
        "states": [
            dict(start=r["trial_id"], input_sha256=r["input_sha256"],
                 **{k: float(v[i]) for k, v in metrics.items()})
            for i, r in enumerate(test["rows"])
        ],
    }


def run(out, updates):
    pools, test = load_splits()
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": "LIBERO Object1, PEAR, offline action prediction",
        "encoder": pools["warm18"]["encoder_manifest"]["model_id"],
        "torch": str(torch.__version__), "updates_per_head": updates, "recipe": RECIPE,
        "eval_states": len(test["rows"]), "eval_draws": int(test["valid"].sum()), "arms": {},
    }
    print("Offline action prediction on 20 recorded states. No simulator or teacher calls.")
    print("Fit             States  Draws      NLL   XYZ error   Grip match")
    for name, pool in pools.items():
        n = len(pool["rows"])
        draws = int(pool["valid"].sum())
        # Give the original demos twice the total replay weight of the new group.
        weights = None
        if n > 18:
            anchor = torch.arange(n) < 18
            weights = torch.where(anchor, 2.0 / anchor.sum(), 1.0 / (~anchor).sum())
        head, losses = trainer.train_head(
            **{k: pool[k] for k in TENSORS}, encoder_manifest=pool["encoder_manifest"],
            updates=updates, state_weights=weights, **RECIPE,
        )
        checkpoint = out / f"{name}.pt"
        trainer.save_portable_checkpoint(
            checkpoint, head, pool["encoder_manifest"], label_count=n,
            round_name=name, objective=RECIPE["objective"],
            extra=dict(updates=updates, training_recipe=RECIPE, demo_replay_ratio=2.0),
        )
        # Evaluate the actual portable output, including its fitted normalizer.
        restored, _ = trainer.load_portable_checkpoint(checkpoint)
        report = score(restored, test)
        results["arms"][name] = dict(
            train_states=n, train_draws=draws, checkpoint=checkpoint.name,
            train_starts=sorted({r["trial_id"] for r in pool["rows"]}),
            minibatch_losses=losses, evaluation=report,
        )
        m = report["mean"]
        print(f"{name:15} {n:6}  {draws:5} {m['nll']:8.2f}   {m['xyz_error_cm']:5.2f} cm"
              f"      {m['gripper_agreement']:6.1%}", flush=True)
    path = out / "results.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Saved three checkpoints and {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/public-experiment"))
    parser.add_argument("--updates", type=int, default=400, help="Optimizer steps per head")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    torch.set_num_threads(1)
    run(args.out, args.updates)
