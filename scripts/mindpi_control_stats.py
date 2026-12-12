"""Paired success comparisons for the five fixed tasks and shared scene seeds.

On the fresh split, opd_vs_demos is primary. Other contrasts and results on the
old split are exploratory. Cluster inference keeps all five tasks for each
numeric seed together. It describes layout variation for these fixed policies,
not uncertainty over training runs or tasks. P-values are two-sided, unadjusted.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

CONTRASTS = (
    ("opd", "demos"),
    ("opd", "weighted"),
    ("opd_fixed", "weighted_fixed"),
    ("opd_fixed", "demos_fixed"),
    ("opd", "warm"),
    ("demos", "warm"),
    ("eight", "warm"),
)
COLUMNS = sorted({name for pair in CONTRASTS for name in pair})


def _grid(rows):
    grid = defaultdict(dict)
    for i, row in enumerate(rows, start=1):
        try:
            task = row["task"].strip()
            seed = int(str(row["seed"]))
            values = {k: row[k] for k in COLUMNS}
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing column or invalid task/seed at row {i}") from exc
        if not task or any(v not in (0, 1, "0", "1") for v in values.values()):
            raise ValueError(f"Expected a task and binary outcomes at row {i}")
        if seed in grid[task]:
            raise ValueError(f"Duplicate observation for {task}, seed {seed}")
        grid[task][seed] = {k: int(v) for k, v in values.items()}
    if len(grid) != 5:
        raise ValueError("Expected exactly five tasks")
    seeds = sorted(next(iter(grid.values())))
    if len(seeds) not in (20, 50) or any(sorted(g) != seeds for g in grid.values()):
        raise ValueError("Expected the same 20 or 50 distinct scene seeds per task")
    return grid, seeds


def _paired(pairs):
    wins = sum(a > b for a, b in pairs)
    losses = sum(a < b for a, b in pairs)
    discordant = wins + losses
    tail = sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
    return dict(
        n=len(pairs),
        left_successes=sum(a for a, _ in pairs),
        right_successes=sum(b for _, b in pairs),
        wins=wins,
        losses=losses,
        delta_pp=100 * (wins - losses) / len(pairs),
        mcnemar_p=min(1.0, 2 * tail / 2**discordant),
    )


def _sum_counts(draws):
    """Integer convolution of independent draws given their multiplicities."""
    counts = {0: 1}
    for options in draws:
        updated = defaultdict(int)
        for total, count in counts.items():
            for value, weight in options.items():
                updated[total + value] += count * weight
        counts = updated
    return counts


def _cluster_stats(differences, n):
    """Each entry is the left minus right success count for one five-task seed."""
    size = len(differences)
    # Swap both policy labels jointly across all tasks at each seed. Include ties.
    null = _sum_counts(Counter([d, -d]) for d in differences)
    observed = abs(sum(differences))
    extreme = sum(count for val, count in null.items() if abs(val) >= observed)

    # Exact empirical percentile bootstrap. For m seeds, count all m**m ordered
    # resamples with replacement. Each seed contributes only -5 to +5 successes.
    boot = _sum_counts([Counter(differences)] * size)

    def endpoint(reverse):
        cumulative = 0
        for value in sorted(boot, reverse=reverse):
            cumulative += boot[value]
            if cumulative * 40 >= size**size:  # 2.5% tail, include boundary mass
                return 100 * value / n

    return dict(
        clusters=size,
        cluster_ci95_pp=[endpoint(False), endpoint(True)],
        cluster_signflip_p=extreme / 2**size,
    )


def analyze(rows):
    """Accept csv.DictReader rows. Wins and percentage-point changes favor the left arm."""
    grid, seeds = _grid(rows)
    results = {}
    for left, right in CONTRASTS:
        paired = {
            task: [(task_rows[s][left], task_rows[s][right]) for s in seeds]
            for task, task_rows in grid.items()
        }
        all_pairs = [pair for task_pairs in paired.values() for pair in task_pairs]
        differences = [sum(a - b for a, b in group) for group in zip(*paired.values(), strict=True)]
        results[f"{left}_vs_{right}"] = dict(
            left=left,
            right=right,
            **_paired(all_pairs),
            **_cluster_stats(differences, len(all_pairs)),
            tasks={task: _paired(values) for task, values in paired.items()},
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    with args.csv_file.open(newline="") as stream:
        print(json.dumps(analyze(csv.DictReader(stream)), indent=2, allow_nan=False))
