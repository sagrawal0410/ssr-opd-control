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
"""Recompute the report from saved trials and refit PEAR and MindPI heads on CPU."""

import argparse
import json
import subprocess
import sys
from contextlib import nullcontext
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
STAGES = {
    "warm18": "Warm start | 18 demonstration states",
    "demos32": "More demos | 18 original + 14 new demonstration states",
    "corrections32": "Corrections | 18 original + 14 student states labeled by PEAR",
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


def progress(updates):
    """Count real optimizer steps only during this single-threaded presentation fit."""
    from torch.optim.optimizer import register_optimizer_step_post_hook

    completed = 0
    milestones = {updates * i // 4 for i in range(1, 5)}

    def on_step(optimizer, args, kwargs):
        nonlocal completed
        completed += 1
        if completed in milestones:
            print(f" {completed}/{updates}", end="\n" if completed == updates else "", flush=True)

    print("  CPU updates", end="", flush=True)
    return register_optimizer_step_post_hook(on_step)


def run(out, updates, present=False, *, full=True):
    pools, test = load_splits()
    out.mkdir(parents=True, exist_ok=True)
    print("ARCHIVED RESULTS  |  Recomputing tables from recorded episodes", flush=True)
    replay = Path(__file__).resolve().with_name("reproduce_results.py")
    subprocess.run([sys.executable, replay, "--out", out / "published"], check=True)

    results = {
        "experiment": "LIBERO Object1, PEAR, offline action prediction",
        "encoder": pools["warm18"]["encoder_manifest"]["model_id"],
        "torch": str(torch.__version__), "updates_per_head": updates, "recipe": RECIPE,
        "eval_states": len(test["rows"]), "eval_draws": int(test["valid"].sum()), "arms": {},
    }
    print("\nFRESH CPU FITS  |  PEAR to SmolVLM2-500M  |  Cream cheese into basket")
    print("Action prediction on 20 held-out states. No simulator or teacher calls.")
    print("Lower NLL and XYZ error are better. Higher gripper agreement is better.")
    if not present:
        print("Fit             States  Draws      NLL   XYZ error   Grip match")
    for stage, (name, pool) in enumerate(pools.items(), 1):
        n = len(pool["rows"])
        draws = int(pool["valid"].sum())
        if present:
            print(f"\n[{stage}/{len(pools)}] {STAGES[name]}")
            try:
                input(f"  Press Enter to fit on {draws} teacher draws ")
            except EOFError:
                raise SystemExit("Presentation stopped. Omit --present for unattended runs.")
            if not sys.stdin.isatty():
                print()
        # Give the original demos twice the total replay weight of the new group.
        weights = None
        if n > 18:
            anchor = torch.arange(n) < 18
            weights = torch.where(anchor, 2.0 / anchor.sum(), 1.0 / (~anchor).sum())
        with progress(updates) if present else nullcontext():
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
        if present:
            print(f"  NLL {m['nll']:.2f}  |  XYZ error {m['xyz_error_cm']:.2f} cm"
                  f"  |  Grip match {m['gripper_agreement']:.1%}", flush=True)
        else:
            print(f"{name:15} {n:6}  {draws:5} {m['nll']:8.2f}   {m['xyz_error_cm']:5.2f} cm"
                  f"      {m['gripper_agreement']:6.1%}", flush=True)
    demo = results["arms"]["demos32"]["evaluation"]["mean"]
    corr = results["arms"]["corrections32"]["evaluation"]["mean"]
    xyz = corr["xyz_error_cm"] - demo["xyz_error_cm"]
    grip = 100 * (corr["gripper_agreement"] - demo["gripper_agreement"])
    results["corrections_minus_demos"] = {"xyz_error_cm": xyz, "gripper_agreement_pp": grip}
    print("\nCorrections minus demos  |  32 states and 56 teacher draws each")
    print(f"XYZ error {xyz:+.2f} cm  |  Grip match {grip:+.1f} percentage points")
    results["robot_outcomes"] = "published/results.json (recorded episodes)"
    if full:
        if __package__:
            from .public_mindpi import run_mindpi
            from .report_compression import run_compression
        else:
            from public_mindpi import run_mindpi
            from report_compression import run_compression

        print("\nPEAR 2.2B  |  Refitting the three replay formats on CPU", flush=True)
        results["compression"] = run_compression(out / "compression")
        for mode, row in results["compression"].items():
            print(f"  {mode.upper()}  {row['mib_per_1000']:.2f} MiB per 1,000 rows")
            row["checkpoint"] = "compression/" + row["checkpoint"]
        print("\nMindPI 2.2B  |  Refitting the four Table 1 student policies per task",
              flush=True)
        results["mindpi"] = run_mindpi(out / "mindpi")
        for policies in results["mindpi"].values():
            for row in policies.values():
                row["checkpoint"] = "mindpi/" + row["checkpoint"]

    heads = list(results["arms"].values()) + list(results.get("compression", {}).values())
    for policies in results.get("mindpi", {}).values():
        heads.extend(policies.values())
    results["checkpoints"] = len(heads)
    results["optimizer_steps"] = sum(h.get("updates", updates) for h in heads)
    path = out / "results.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"\nSaved and reloaded {len(heads)} CPU heads over "
          f"{results['optimizer_steps']:,} optimizer steps.")
    print(f"Fresh CPU metrics and checkpoints  {path}")
    print(f"Report tables from recorded trials  {out / 'published/README.md'}")
    print("Robot success and hardware timings come from the original runs. "
          "This CPU experiment does not launch LIBERO or call a teacher.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/public-experiment"))
    parser.add_argument("--updates", type=int, help="Run only the three 500M fits with N updates")
    parser.add_argument("--quick", action="store_true", help="Only refit the three 500M heads")
    parser.add_argument("--present", action="store_true",
                        help="Pause before each CPU fit and show live optimizer progress")
    args = parser.parse_args()
    if args.updates is not None and args.updates < 1:
        parser.error("--updates must be positive")
    torch.set_num_threads(1)
    run(args.out, args.updates or 400, present=args.present,
        full=not (args.present or args.quick or args.updates is not None))
