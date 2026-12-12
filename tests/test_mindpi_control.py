"""Check the causal contrast and sampling semantics of the MindPI controls."""

import importlib
from pathlib import Path

import pytest
import torch


def test_midpoints_nested_without_replacement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    c = importlib.import_module("mindpi_control")
    # The same selection rule applies to each round, excluding prior replacements.
    first = c.midpoints(range(12), 3)
    assert first == [2, 6, 10]
    remaining = [i for i in range(12) if i not in first]
    second = c.midpoints(remaining, 4)
    assert second == [1, 4, 7, 9]
    assert not set(first) & set(second)
    assert c.midpoints([], 0) == []
    with pytest.raises(ValueError):
        c.midpoints([1], 2)
    assert not set(c.NEW_SEEDS).intersection(sum(c.SPLITS.values(), []))


def test_same_weight_control_keeps_true_source_metadata():
    from scripts.mindpi_poster_learning import fit
    from ssr_opd.native_chunk import fit_feature_calibration

    x = torch.randn(4, 5)
    y = torch.zeros(4, 2, 16, 7)
    y[:, :, :, -1] = -1.0
    args = (
        x,
        y,
        fit_feature_calibration(x[:2]),
        dict(min=[-1.0] * 6 + [0.0], max=[1.0] * 7, mask=[True] * 6 + [False]),
    )
    groups = ["demo"] * 3 + ["correction"]
    opd, original = fit(*args, groups, 4, 7)
    weighted, m = fit(*args, ["demo"] * 4, 4, 7, replay_groups=groups)
    _, standard = fit(*args, ["demo"] * 4, 4, 7)
    assert m["demos"] == 4 and m["corrections"] == 0 and m["unit_weight_slots"] == [3]
    assert m["replay_weights"] == original["replay_weights"]
    assert standard["replay_weights"] == [0.25] * 4
    assert m["loss_history"] == original["loss_history"]
    for k, v in opd.state_dict().items():
        assert torch.equal(v, weighted.state_dict()[k])
