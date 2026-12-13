"""Cross-check the report tables and ensure corrupt receipts cannot silently pass."""

import json
import shutil
from pathlib import Path

import pytest

from scripts.report_pear import pear_markdown, pear_system

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets"
CURVE = [{"round": i, "report": n} for i, n in enumerate([5, 13, 17])]


def test_pear_report_results():
    s = pear_system(ASSETS, CURVE)
    assert [r["states"] for r in s["rounds"]] == [21, 24]
    assert [r["calls"] for r in s["rounds"]] == [66, 46]
    assert [r["fit_seconds"] for r in s["rounds"]] == [15, 11]
    assert s["totals"]["demo_calls"] == 103
    assert s["totals"]["correction_calls"] == 9
    assert s["totals"]["fit_seconds"] == 26
    assert round(s["totals"]["elapsed_seconds"] / 60) == 78
    assert round(s["totals"]["retained_throughput"], 2) == 0.90
    assert [r["successes"] for r in s["storage"].values()] == [8, 11, 0]
    md = "\n".join(pear_markdown(s))
    for metric in ("38/750", "340/750", "43,252", "84.4 s", "3.2 ms", "15.31"):
        assert metric in md


@pytest.mark.parametrize("mode", ["pool", "fake", "assisted", "duplicate"])
def test_reject_invalid_pear_measurements(tmp_path, mode):
    root = tmp_path / "full-system-4090"
    shutil.copytree(ASSETS / root.name, root)
    if mode == "pool":
        path = root / "live/r2_pool.json"
        data = json.loads(path.read_text())
        data["correction"] += 1
    elif mode == "fake":
        path = root / "stress/stress_summary.json"
        data = json.loads(path.read_text())
        data[1]["fake"] = True
    else:
        path = root / "extras/eval_fp16_summary.json"
        data = json.loads(path.read_text())
        if mode == "assisted":
            data[0]["teacher_calls"] = 1
        else:
            data[0] = data[1]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="counts|stress replay|unassisted"):
        pear_system(tmp_path, CURVE)
