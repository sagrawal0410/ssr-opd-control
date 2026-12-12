"""Paired outcome and seed-dependence checks with synthetic binary outcomes."""

import csv
import io
import json
from itertools import product
from math import ceil

import pytest

from scripts.mindpi_control_stats import COLUMNS, _cluster_stats, analyze


def rows(size=20):
    return [
        dict(task=f"task-{t}", seed=s, extra="metadata", **dict.fromkeys(COLUMNS, 0))
        for t in range(5)
        for s in range(size)
    ]


def test_success_counts_and_seed_dependence():
    data = rows()
    # All five gains are from one shared seed. A joint swap has p=1.
    for r in data:
        r.update(opd=int(r["seed"] == 0), eight=1, weighted=int(r["seed"] == 1))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(reversed(data))
    stream.seek(0)
    result = analyze(csv.DictReader(stream))
    assert result == analyze(data)
    json.dumps(result, allow_nan=False)
    assert set(result) == {
        "opd_vs_demos", "opd_vs_weighted", "opd_fixed_vs_weighted_fixed",
        "opd_fixed_vs_demos_fixed", "opd_vs_warm", "demos_vs_warm", "eight_vs_warm",
    }
    d = result["opd_vs_demos"]
    assert (d["left"], d["right"]) == ("opd", "demos")
    assert (d["n"], d["clusters"]) == (100, 20)
    assert (d["left_successes"], d["right_successes"]) == (5, 0)
    assert (d["wins"], d["losses"], d["delta_pp"]) == (5, 0, 5)
    assert d["cluster_ci95_pp"] == [0, 15]
    assert d["cluster_signflip_p"] == 1
    assert d["mcnemar_p"] == 2 / 32
    assert all(t["wins"] == 1 and t["n"] == 20 for t in d["tasks"].values())
    assert result["opd_vs_weighted"]["losses"] == 5
    assert result["eight_vs_warm"]["delta_pp"] == 100
    assert result["demos_vs_warm"]["mcnemar_p"] == 1
    assert result["demos_vs_warm"]["cluster_ci95_pp"] == [0, 0]


def test_fifty_seed_sign_flip_and_within_seed_cancelation():
    data = rows(50)
    for r in data:
        r["demos"] = int(r["seed"] < 10)
        r["weighted"] = int(r["task"] == "task-0")
        r["opd"] = int(r["task"] == "task-1")
    result = analyze(data)
    assert result["demos_vs_warm"]["n"] == 250
    assert result["demos_vs_warm"]["cluster_signflip_p"] == 2 / 2**10
    assert result["opd_vs_demos"]["delta_pp"] == 0
    assert result["opd_vs_weighted"]["cluster_ci95_pp"] == [0, 0]
    assert result["opd_vs_weighted"]["wins"] == 50
    assert result["opd_vs_weighted"]["losses"] == 50


def test_exact_cluster_distributions_match_direct_enumeration():
    deltas = (2, -4, -1, -1, 0)
    resamples = sorted(sum(x) for x in product(deltas, repeat=len(deltas)))
    flips = [sum(x) for x in product(*[(v, -v) for v in deltas])]
    tail = ceil(len(resamples) / 40)
    out = _cluster_stats(deltas, 25)
    assert out["cluster_ci95_pp"] == [4 * resamples[tail - 1], 4 * resamples[-tail]]
    assert out["cluster_signflip_p"] == sum(abs(x) >= 4 for x in flips) / len(flips)


def test_invalid_grids():
    data = rows()
    for invalid in ([], data[:-1], data[20:], rows(49), data + [data[0]]):
        with pytest.raises(ValueError):
            analyze(invalid)
    for change in ({"seed": 999}, {"opd": "yes"}, {"warm": 2}, {"eight": None}, {"task": ""}):
        with pytest.raises(ValueError):
            analyze([dict(data[0], **change), *data[1:]])
    del data[0]["weighted_fixed"]
    with pytest.raises(ValueError):
        analyze(data)
