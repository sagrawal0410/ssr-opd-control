"""Smoke tests for the published, dependency-free reproduction command."""

import csv
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(root, cwd, *args):
    return subprocess.run(
        [sys.executable, "-E", "-S", "-B", root / "scripts/reproduce_results.py", *args],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )


def test_offline_results_from_another_directory(tmp_path):
    # -E -S ignores the development environment and installed site-packages.
    result = run(ROOT, tmp_path)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "results/reproduced"
    data = json.loads((output / "results.json").read_text())
    main = data["mindpi"]["contrasts"]["opd_vs_demos"]
    assert (main["left_successes"], main["right_successes"]) == (128, 121)
    assert main["cluster_ci95_pp"] == [-5.2, 10.8]
    assert data["corrections_only"]["totals"] == {"warm": 22, "opd": 41, "demos": 86}
    assert [r["gate"] for r in data["pear_p2"]] == [5, 11, 14]
    assert [r["report"] for r in data["pear_p2"]] == [5, 13, 17]
    text = (output / "README.md").read_text(encoding="utf-8")
    assert "128 vs 121" in text
    assert "| Total | 22 | 121 | 148 | 128 | 246 |" in text
    assert "| Two-draw NLL | 124 | 54 | 67 | 75 |" in text
    assert "131 vs 144" in text and "131 vs 124" in text
    assert "38/750" in text and "340/750" in text
    assert data["pear_system"]["totals"]["calls"] == 112
    assert data["mindpi_extras"]["gate"]["selection"] == [12, 40, 56]
    assert "128/250" in "".join(ET.parse(output / "comparison.svg").getroot().itertext())
    assert run(ROOT, tmp_path, "--out", output).returncode == 0


def test_broken_grid_does_not_publish(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        "reproduce_results.py", "mindpi_control_stats.py", "mindpi_control_results.py",
        "report_mindpi.py", "report_pear.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, scripts)
    source = Path("docs/assets/mindpi-control-20261211/fresh-250.csv")
    with (ROOT / source).open(newline="") as f:
        rows = list(csv.reader(f))
    rows[1] = rows[2]
    (tmp_path / source.parent).mkdir(parents=True)
    with (tmp_path / source).open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    result = run(tmp_path, tmp_path, "--out", "test-output")
    assert result.returncode != 0
    assert "duplicate" in result.stderr
    assert not (tmp_path / "test-output").exists()


def test_refuses_to_clobber_other_readmes(tmp_path):
    (tmp_path / "README.md").write_text("My project")
    result = run(ROOT, tmp_path, "--out", ".")
    assert result.returncode != 0 and "overwrite" in result.stderr
    assert (tmp_path / "README.md").read_text() == "My project"
    assert not (tmp_path / "results.json").exists()
