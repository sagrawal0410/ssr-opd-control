from pathlib import Path

import pytest

from scripts import report_mindpi

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets"


def test_mindpi_report_from_episode_records():
    data = report_mindpi.mindpi_extras(ASSETS)
    gate = data["gate"]
    assert gate["selection"] == [12, 40, 56] and gate["report"] == [15, 41, 42]
    bowl = gate["tasks"]["spatial0_bowl_between"]
    assert bowl["selection"] == [2, 8, 11] and bowl["report"] == [4, 10, 5]
    assert gate["tasks"]["object1_cream_cheese"]["heads"][-1] == "r2_u400_s7"  # tie
    assert gate["tasks"]["object2_salad_dressing"]["heads"][-1] == "r1_u1600_s7"  # held
    assert gate["used_rows"] == {"warm": 76, "opd": 264, "demos": 271, "weighted": 242}
    assert (gate["pool_rows"], gate["corrections"], gate["new_demos"]) == (299, 57, 22)
    assert data["recovery"] == {
        "early": {"successes": 5, "n": 10},
        "late": {"successes": 0, "n": 17},
        "late_requests": 45,
        "requests": 57,
    }
    lines = report_mindpi.mindpi_markdown(data)
    assert "| DAgger-style MSE | 121 | 55 | 58 | 57 |" in lines
    assert "| Two-draw NLL | 124 | 54 | 67 | 75 |" in lines
    assert "60.5% fewer rows" in "\n".join(lines)


@pytest.mark.parametrize(
    "file,column,value,reason",
    [
        ("mse500.csv", "seed", "6001", "duplicate"),
        ("gate.csv", "success", "2", "selection outcome"),
        ("paired-report.csv", "r1_head", "warm", "deployed head"),
        ("recovery.csv", "archived_request_id", "unverified", "recovery prefix"),
    ],
)
def test_corrupt_mindpi_records_rejected(monkeypatch, file, column, value, reason):
    original = report_mindpi._rows

    def corrupt(path):
        rows = original(path)
        if path.name == file:
            rows[0][column] = value
        return rows

    monkeypatch.setattr(report_mindpi, "_rows", corrupt)
    with pytest.raises(ValueError, match=reason):
        report_mindpi.mindpi_extras(ASSETS)
