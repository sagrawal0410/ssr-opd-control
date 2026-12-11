"""Guard against accidental changes to the paired starts and reporting logic."""

import copy
import importlib
from pathlib import Path

import pytest

from scripts.mindpi_poster_results import changes


def test_paired_final_comparison_counts_losses_not_only_gains():
    assert changes([False] * 6, [True] * 6) == {
        "gained": 6, "lost": 0, "unchanged": 0, "paired_exact_two_sided": 2 / 64,
    }
    assert changes([True, False], [False, True])["paired_exact_two_sided"] == 1.0
    assert changes([True], [True])["paired_exact_two_sided"] == 1.0
    with pytest.raises(ValueError):
        changes([True], [])


def test_gate_and_report_use_distinct_paired_unassisted_starts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_mindpi_poster")
    assert len(set(sum(runner.SPLITS.values(), []))) == 48
    for split in ("gate", "report"):
        reference = dict(
            split=split, checkpoint="warm",
            episodes=[dict(seed=s, checkpoint="warm", teacher_queries=0, success=False,
                           pool_sha256="locked", first_input=str(s)) for s in runner.SPLITS[split]],
        )
        current = copy.deepcopy(reference)
        current["episodes"][1]["success"] = True
        assert sum(runner.paired(current, reference, split)) == 1
        current["episodes"][2]["first_input"] = "different"
        with pytest.raises(ValueError, match="initial observations"):
            runner.paired(current, reference, split)
        current["episodes"][2]["teacher_queries"] = 1
        with pytest.raises(AssertionError):
            runner.paired(current, reference, split)
