"""Check complete pools, including bad rows outside the simulator spot checks."""
from types import SimpleNamespace

import numpy as np
import pytest

import make_fresh_starts as generator


@pytest.mark.parametrize("fault,passed", [(None, True), ("nan", False), ("duplicate", False)])
def test_full_pool_validation(monkeypatch, tmp_path, fault, passed):
    states = np.arange(14, dtype=float).reshape(7, 2) + 100
    if fault == "nan":
        states[-1, 0] = np.nan
    elif fault == "duplicate":
        states[-1] = states[0]
    path = tmp_path / "states.npy"
    np.save(path, states)
    monkeypatch.setattr(generator, "sim", lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generator, "layout", lambda env, start:
                        states[start - 1000] if start >= 1000 else np.array([start, start + 1]))
    result = generator.check({}, 1, path, 7)
    assert result["passed"] is passed
    assert result["all_rows_checked"] == 7


def test_single_layout_smoke_pool(monkeypatch, tmp_path):
    path = tmp_path / "single.npy"
    np.save(path, [[100.0, 101.0]])
    monkeypatch.setattr(generator, "sim", lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generator, "layout", lambda env, start:
                        np.array([100, 101]) if start >= 1000 else np.array([start, start + 1]))
    assert generator.check({}, 1, path, 1)["passed"]
