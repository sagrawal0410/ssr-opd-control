"""Split routing and leakage guards without a teacher, GPU, or simulator process."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from live_demo.live_loop import DEFAULTS, LiveLoop, validate_start_pools


@pytest.mark.parametrize("dry", [True, False])
def test_dashboard_flags_only_dry_runs(tmp_path, dry):
    loop = object.__new__(LiveLoop)
    loop.cfg, loop.rd, loop.tel, loop.dry = DEFAULTS, tmp_path, Mock(), dry
    loop._emit_run_start()
    loop.tel.emit.assert_called_once()
    event = loop.tel.emit.call_args
    assert event.args == ("run_start",)
    assert event.kwargs["simulated"] is dry


@pytest.fixture
def pools(tmp_path):
    cfg = dict(DEFAULTS)
    for i, kind in enumerate(("practice", "gate", "report"), 1):
        path = tmp_path / f"{kind}.npy"
        np.save(path, np.arange(12, dtype=float).reshape(3, 4) + i * 100)
        metadata = dict(suite="libero_object", task_id=1, first_start=1000, count=3,
                        state_dim=4, seeds=list(range(i * 10000, i * 10000 + 3)),
                        checked=True, check={"passed": True},
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix(".json").write_text(json.dumps(metadata))
        cfg[f"{kind}_starts"] = "1000-1002"
        cfg["fresh_starts" if kind == "practice" else f"{kind}_fresh_starts"] = str(path)
    return cfg


def change_metadata(cfg, key, **changes):
    path = Path(cfg[key]).with_suffix(".json")
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("kind", ["practice", "gate", "report"])
@pytest.mark.parametrize("explicit_pools", [False, True])
def test_evaluate_routes_pool_without_inheriting_template(tmp_path, pools, kind, explicit_pools):
    cfg = pools if explicit_pools else dict(DEFAULTS, fresh_starts=pools["fresh_starts"])
    loop = object.__new__(LiveLoop)
    loop.cfg, loop.rd, loop.stop = cfg, tmp_path, None

    def make_plan(*args):
        path = Path(args[-1])
        path.parent.mkdir(parents=True, exist_ok=True)
        # Reusing a template must never leak the practice pool into gate/report.
        path.write_text(json.dumps({"fresh_starts": "stale-practice.npy"}))
        return 0

    loop.steps = SimpleNamespace(run=make_plan)
    # Stop after writing the real plan, before launching any GPU subprocess.
    loop.slots = SimpleNamespace(acquire=lambda *_: False)
    assert loop.evaluate("test", "head.pt", "student", cfg[f"{kind}_starts"],
                         tmp_path / "output", kind, 0, "student") is None
    plan = json.loads((tmp_path / "plans/test.json").read_text())
    key = "fresh_starts" if kind == "practice" else f"{kind}_fresh_starts"
    expected = cfg.get(key)
    assert plan.get("fresh_starts") == (str(Path(expected).resolve()) if expected else None)
    assert plan["archive_observations"] is (kind == "practice")


def test_default_native_splits_unchanged():
    assert validate_start_pools(DEFAULTS) == []


def test_same_row_ids_allowed_for_disjoint_seed_pools(pools):
    assert validate_start_pools(pools) == []


def test_native_gate_report_overlap_rejected():
    errors = validate_start_pools(dict(DEFAULTS, report_starts="29-49"))
    assert any("gate_starts overlap report_starts" in error for error in errors)


def test_fresh_report_requires_its_own_pool(pools):
    pools["report_fresh_starts"] = None
    assert any("report_fresh_starts" in error for error in validate_start_pools(pools))


def test_same_seed_in_separate_files_is_rejected(pools):
    change_metadata(pools, "report_fresh_starts", seeds=[10000, 30001, 30002])
    assert any("practice_starts overlap report_starts" in error
               for error in validate_start_pools(pools))


def test_identical_file_with_different_seed_claims_is_rejected(pools):
    source, dest = Path(pools["fresh_starts"]), Path(pools["report_fresh_starts"])
    dest.write_bytes(source.read_bytes())
    change_metadata(pools, "report_fresh_starts",
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    assert any("practice_starts overlap report_starts" in error
               for error in validate_start_pools(pools))


@pytest.mark.parametrize("changes,match", [
    ({"task_id": 2}, "suite/task"),
    ({"suite": "libero_goal"}, "suite/task"),
    ({"sha256": "invalid"}, "SHA256"),
    ({"check": {"passed": False}}, "passed simulator check"),
    ({"checked": False}, "passed simulator check"),
    ({"count": 2}, "one unique seed"),
    ({"seeds": [20000, 20000, 20002]}, "one unique seed"),
])
def test_invalid_receipt_rejected(pools, changes, match):
    change_metadata(pools, "gate_fresh_starts", **changes)
    assert any(match in error for error in validate_start_pools(pools))


def test_out_of_range_heldout_row_rejected(pools):
    pools["gate_starts"] = "1000-1003"
    assert any("gate_starts exceed" in error for error in validate_start_pools(pools))
