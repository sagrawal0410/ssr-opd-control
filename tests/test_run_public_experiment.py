import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from scripts import run_public_experiment as runner


def test_public_cli_trains_and_reloads_all_three_heads_from_another_directory(tmp_path):
    script = Path(runner.__file__).resolve()
    subprocess.run(
        [sys.executable, str(script), "--updates", "2"], cwd=tmp_path, check=True,
    )
    out = tmp_path / "results" / "public-experiment"
    report = json.loads((out / "results.json").read_text())
    assert report["eval_states"] == 20 and report["eval_draws"] == 40
    expected = {"warm18": (18, 28), "demos32": (32, 56), "corrections32": (32, 56)}
    assert set(report["arms"]) == set(expected)
    hashes = set()
    weights = {}
    for arm, result in report["arms"].items():
        assert (result["train_states"], result["train_draws"]) == expected[arm]
        assert len(result["minibatch_losses"]) == 2
        assert all(math.isfinite(v) for v in result["minibatch_losses"])
        head, payload = runner.trainer.load_portable_checkpoint(out / result["checkpoint"])
        assert payload["unique_labeled_states"] == expected[arm][0] and not head.training
        weights[arm] = head.means.weight
        states = result["evaluation"]["states"]
        assert Counter(s["start"] for s in states) == {6: 5, 7: 5, 8: 5, 9: 5}
        assert not set(result["train_starts"]).intersection(s["start"] for s in states)
        hashes.update(s["input_sha256"] for s in states)
        for key, mean in result["evaluation"]["mean"].items():
            assert math.isfinite(mean)
            assert mean == pytest.approx(sum(s[key] for s in states) / len(states), abs=1e-5)
    assert len(hashes) == 20
    assert not torch.equal(weights["demos32"], weights["corrections32"])


def test_refuses_evaluation_start_leakage(monkeypatch, tmp_path):
    path = tmp_path / "overlap.pt"
    pool = torch.load(runner.POOLS["demos32"], map_location="cpu", weights_only=True)
    pool["rows"][-1]["trial_id"] = 8
    torch.save(pool, path)
    monkeypatch.setitem(runner.POOLS, "demos32", path)
    with pytest.raises(ValueError, match="overlapping evaluation start"):
        runner.load_splits()
