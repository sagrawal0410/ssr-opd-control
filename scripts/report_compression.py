"""Refit the three 2.2B PEAR replay-storage heads from the 32 cached demo states."""

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:  # Direct script invocation gives Python only the scripts/ directory.
    sys.path.insert(0, str(ROOT))

from experiments.real.compress_features import compress_features  # noqa: E402
from scripts import simple_opd_train as trainer  # noqa: E402

ASSETS = ROOT / "docs/assets"
POOL = ASSETS / "multi-budget-opd/budget50/22b-off-policy-forward_kl-features.pt"
RECIPE = ROOT / "experiments/real/arms/F_fair/fresh_s7.json"
STORAGE = ASSETS / "full-system-4090/extras"


def _formats(pool):
    """Check the live byte counts against the original compression measurements."""
    x = pool["features"]
    original = x.shape[1] * x.element_size()
    yield "fp32", x, original
    for mode in ("fp16", "int8"):
        reconstructed, stats = compress_features(pool, mode)
        reference = json.loads((STORAGE / f"demo32_{mode}.pt.json").read_text())
        for key in ("states", "dim", "exact_columns", "stored_bytes_per_state"):
            if stats[key] != reference[key]:
                raise ValueError(f"{mode} replay {key} differs from the recorded experiment")
        if original != reference["fp32_bytes_per_state"]:
            raise ValueError("Unexpected FP32 storage size")
        yield mode, reconstructed["features"], int(stats["stored_bytes_per_state"])


def run_compression(out: Path) -> dict:
    """Train and reload actual heads. Scores here measure training NLL only."""
    pool = torch.load(POOL, map_location="cpu", weights_only=True)
    arm = json.loads(RECIPE.read_text())
    manifest = pool["encoder_manifest"]
    y, valid = pool["targets"].float(), pool["valid"].bool()
    if (len(pool["rows"]) != 32 or int(valid.sum()) != 56
            or any(r["origin"] != "demonstration" for r in pool["rows"])):
        raise ValueError("Expected 32 PEAR demonstration states with 56 valid draws")
    formats = list(_formats(pool))
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode, x, size in formats:
        # In fit_arm.py every row is a demonstration, so normalized weights are uniform.
        head, losses = trainer.train_head(
            features=x.float(), targets=y, valid=valid, encoder_manifest=manifest,
            objective=arm["objective"], updates=arm["max_updates"], seed=arm["seed"],
            **arm["training"],
        )
        path = out / f"{mode}.pt"
        trainer.save_portable_checkpoint(
            path, head, manifest, label_count=len(x), round_name=f"demo32_{mode}_s7",
            objective=arm["objective"], extra=dict(arm=arm, compression=mode),
        )
        restored, _ = trainer.load_portable_checkpoint(path)
        with torch.inference_mode():
            before = head.state_losses(x, y, valid)
            after = restored.state_losses(x, y, valid)
            torch.testing.assert_close(after, before)
            nll = float(after.mean())
        if not math.isfinite(nll) or len(losses) != arm["max_updates"]:
            raise ValueError(f"{mode} fit is incomplete or nonfinite")
        results[mode] = dict(
            mib_per_1000=size * 1000 / 2**20, updates=len(losses), checkpoint=path.name,
            training_nll=nll, bytes_per_state=size, states=len(x),
        )
    return results
