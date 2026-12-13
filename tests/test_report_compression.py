import json
import math

import pytest
import torch

from scripts import report_compression as replay


def test_refit_replay_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "compression"
    with torch.random.fork_rng(devices=[]):
        results = replay.run_compression(out)
    assert list(results) == ["fp32", "fp16", "int8"]
    for mode, expected in zip(results, (28792, 16056, 9692)):
        row = results[mode]
        assert row["bytes_per_state"] == expected
        assert row["mib_per_1000"] == expected * 1000 / 2**20
        assert row["updates"] == 400
        assert math.isfinite(row["training_nll"])
        _, payload = replay.trainer.load_portable_checkpoint(out / row["checkpoint"])
        assert payload["unique_labeled_states"] == 32
        assert payload["compression"] == mode
        assert payload["arm"]["seed"] == 7
        assert "success" not in row


def test_wrong_storage_record_rejected_before_training(tmp_path, monkeypatch):
    receipt = "demo32_fp16.pt.json"
    data = json.loads((replay.STORAGE / receipt).read_text())
    data["stored_bytes_per_state"] += 1
    (tmp_path / receipt).write_text(json.dumps(data))
    monkeypatch.setattr(replay, "STORAGE", tmp_path)
    out = tmp_path / "compression"
    with pytest.raises(ValueError, match="stored_bytes_per_state"):
        replay.run_compression(out)
    assert not out.exists()
