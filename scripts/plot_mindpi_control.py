"""Render the earlier and confirmation comparisons as separate panels."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mindpi_control_results import compare
from mindpi_control_stats import analyze
from plot_mindpi_poster import GRID, INK, SLATE, TASKS, TEAL, VIOLET


def earlier(root):
    with (root / "previous-100.csv").open() as f:
        rows = [{k: int(v) if k != "task" else v for k, v in r.items()} for r in csv.DictReader(f)]
    obs = json.loads((root / "previous-100.json").read_text())
    summary = {}
    for arm in ("demos", "weighted"):
        key = "opd_vs_" + arm
        summary[key] = compare(rows, "opd", arm)
        assert summary[key] == obs[key]
    summary["opd_vs_demos"]["tasks"] = {
        task: compare([r for r in rows if r["task"] == task], "opd", "demos") for task in TASKS
    }
    summary["opd_vs_warm"] = compare(rows, "opd", "warm")
    summary["demos_vs_warm"] = compare(rows, "demos", "warm")
    summary["weighted_vs_warm"] = compare(rows, "weighted", "warm")
    return summary


def draw(root, previous=False):
    if previous:
        return panel(earlier(root), previous=True)
    with (root / "fresh-250.csv").open() as stream:
        data = analyze(list(csv.DictReader(stream)))
    if data != json.loads((root / "contrasts.json").read_text()):
        raise ValueError("Paired observations disagree with saved contrasts")
    main = data["opd_vs_demos"]
    if main["n"] != 250 or main["clusters"] != 50 or set(main["tasks"]) != set(TASKS):
        raise ValueError("Expected 50 shared seeds on each of five tasks")
    return panel(data, previous=False)


def panel(data, previous):
    main = data["opd_vs_demos"]
    n = main["n"]
    m = n // 5
    fig = plt.figure(figsize=(13.5, 5.65), facecolor="white")
    fig.text(
        0.025,
        0.902,
        "Do on-policy corrections improve the student?",
        weight="bold",
        fontsize=21,
        color=INK,
    )
    fig.text(
        0.025,
        0.833,
        f"MindPI   /   SmolVLM2-2.2B   /   {n} paired LIBERO starts   /   Student acts alone   /   "
        + ("Original evaluation" if previous else "Fresh evaluation"),
        fontsize=12,
        color=SLATE,
    )
    fig.add_artist(Line2D([0.025, 0.975], [0.788, 0.788], color=GRID, lw=1.1))
    fig.add_artist(Line2D([0.49, 0.49], [0.16, 0.745], color=GRID))
    fig.text(0.025, 0.713, f"A    Successes per {m} starts", fontsize=14, weight="bold", color=INK)
    fig.text(
        0.511,
        0.713,
        "B    Paired difference in success rate",
        fontsize=14,
        weight="bold",
        color=INK,
    )
    for x, key, label, color, marker in [
        (0.034, "right_successes", "Demos only", VIOLET, "s"),
        (0.245, "left_successes", "Demos + OPD", TEAL, "o"),
    ]:
        fig.add_artist(Line2D([x], [0.649], marker=marker, color=color, ms=8))
        fig.text(
            x + 0.014, 0.64, f"{label}   {main[key]}/{n}", color=color, weight="bold", fontsize=11.5
        )
    fig.text(
        0.511, 0.64, "Percentage points with 95% bootstrap intervals", color=SLATE, fontsize=11.5
    )
    left = fig.add_axes([0.155, 0.218, 0.298, 0.37])
    right = fig.add_axes([0.701, 0.218, 0.219, 0.37])
    for ax in [left, right]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=11, pad=8, colors=SLATE)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="x", color=GRID, lw=0.85)
        ax.set_axisbelow(True)
        ax.set_ylim(4.48, -0.48)
    left.set_xlim(-1, m + 1)
    left.set_xticks(range(0, m + 1, 5 if previous else 10))
    left.set_yticks(range(5), list(TASKS.values()))
    for i, slug in enumerate(TASKS):
        obs = main["tasks"][slug]
        x, y = obs["right_successes"], obs["left_successes"]
        left.plot([x, y], [i - 0.09, i + 0.09], color="#a9bbc0", lw=2.7)
        for a, b, col, m in [(x, i - 0.09, VIOLET, "s"), (y, i + 0.09, TEAL, "o")]:
            left.plot(a, b, m, color=col, mec="white", mew=0.85, ms=10, clip_on=False)
    pairs = [
        ("opd_vs_demos", "OPD − demos"),
        ("opd_vs_weighted", "OPD − weighted demos"),
        ("opd_fixed_vs_weighted_fixed", "Same fit and weights¹"),
        ("opd_vs_warm", "OPD − two demos"),
        ("demos_vs_warm", "Demos − two demos"),
    ]
    if previous:
        pairs.pop(2)
        pairs.append(("weighted_vs_warm", "Weighted − two demos"))
    right.set_yticks(range(5), [label for _, label in pairs])
    right.axvline(0, color=SLATE, lw=1.25)
    end = 2 if previous else 3
    right.axhline(end - 0.5, color=GRID, lw=1.1, clip_on=False, xmin=-0.865, xmax=1.245)
    limits = [v for k, _ in pairs for v in data[k]["cluster_ci95_pp"]] + [0]
    lo = (min(limits) - 2) // 10 * 10
    hi = (max(limits) + 11) // 10 * 10
    right.set_xlim(lo, hi)
    step = 10 if hi - lo <= 60 else 20
    right.set_xticks(range(int(lo // step * step + (step if lo % step else 0)), int(hi) + 1, step))
    for i, (k, _) in enumerate(pairs):
        delta = data[k]["delta_pp"]
        a, b = data[k]["cluster_ci95_pp"]
        color = TEAL if i < end else SLATE
        right.plot([a, b], [i, i], lw=2.3, color=color, solid_capstyle="round")
        right.plot(delta, i, "o", ms=9, color=color, mec="white", mew=0.85)
        right.text(
            1.247,
            i,
            f"{delta:+.1f}".replace("-", "−"),
            ha="right",
            va="center",
            weight="bold",
            fontsize=11.5,
            color=color,
            transform=right.get_yaxis_transform(),
        )
    fig.text(
        0.025,
        0.071,
        "Weighted demos preserve the per-row sampling probabilities used by OPD. "
        "Intervals resample 20 scene seeds."
        if previous
        else "¹ OPD minus demos with identical replay weights, 299 training rows, seed 7 and 1,600 "
        "updates. Intervals resample 50 scene seeds.",
        fontsize=10.6,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--previous", action="store_true")
    args = parser.parse_args()
    folder = args.root
    plt.rcParams["pdf.fonttype"] = 42
    figure = draw(folder, args.previous)
    name = "previous" if args.previous else "matched"
    for ext in ("pdf", "png"):
        figure.savefig(folder / (name + "." + ext), dpi=220)
    plt.close(figure)
