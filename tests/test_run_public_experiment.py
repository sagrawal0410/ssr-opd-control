import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from scripts import run_public_experiment as runner


@pytest.mark.parametrize("present", [False, True])
def test_public_cli_trains_and_reloads_all_three_heads_from_another_directory(tmp_path, present):
    script = Path(runner.__file__).resolve()
    command = [sys.executable, str(script), "--updates", "2"]
    if present:
        command.append("--present")
    result = subprocess.run(
        command, cwd=tmp_path, check=True, capture_output=True, text=True, timeout=60,
        input="\n\n\n" if present else "",
    )
    output = result.stdout
    assert output.index("ARCHIVED RESULTS") < output.index("FRESH CPU FITS")
    assert output.count("Press Enter") == (3 if present else 0)
    if present:
        for stage in range(1, 4):
            section = output.split(f"[{stage}/3]")[1].split("\n\n")[0]
            assert section.index("Press Enter") < section.index("2/2") < section.index("NLL")
            assert "Grip match" in section and "XYZ error" in section
    out = tmp_path / "results" / "public-experiment"
    archive = out / "published"
    assert (archive / "README.md").is_file() and (archive / "comparison.svg").is_file()
    published = json.loads((archive / "results.json").read_text())
    assert published["mindpi"]["n"] == 250 and len(published["pear_p2"]) == 3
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
    demo = report["arms"]["demos32"]["evaluation"]["mean"]
    corr = report["arms"]["corrections32"]["evaluation"]["mean"]
    xyz = corr["xyz_error_cm"] - demo["xyz_error_cm"]
    grip = 100 * (corr["gripper_agreement"] - demo["gripper_agreement"])
    assert report["corrections_minus_demos"] == {"xyz_error_cm": xyz, "gripper_agreement_pp": grip}
    assert f"XYZ error {xyz:+.2f} cm" in output
    assert f"Grip match {grip:+.1f} percentage points" in output


def test_refuses_evaluation_start_leakage(monkeypatch, tmp_path):
    path = tmp_path / "overlap.pt"
    pool = torch.load(runner.POOLS["demos32"], map_location="cpu", weights_only=True)
    pool["rows"][-1]["trial_id"] = 8
    torch.save(pool, path)
    monkeypatch.setitem(runner.POOLS, "demos32", path)
    with pytest.raises(ValueError, match="overlapping evaluation start"):
        runner.load_splits()
