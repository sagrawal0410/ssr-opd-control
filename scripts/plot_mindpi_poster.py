"""Plot deployed student scores from the held-out MindPI poster report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TASKS = {
    "object1_cream_cheese": "Cream cheese",
    "object0_soup": "Alphabet soup",
    "object2_salad_dressing": "Salad dressing",
    "spatial0_bowl_between": "Bowl on plate",
    "goal0_open_middle_drawer": "Middle drawer",
}
STAGES = ("Warm start", "Round 1", "Round 2")
INK, SLATE, TEAL, VIOLET = "#172f3a", "#496270", "#006f73", "#614698"
GRID, TINT = "#d5e1e5", "#eaf3f4"


def check(data):
    """Keep gate scores out of the figure. Each retained head reuses one report."""
    tasks = data["tasks"]
    if data["order"] != ["warm", "deployed_round_1", "deployed_round_2"]:
        raise ValueError("Unexpected report order")
    if set(tasks) != set(TASKS) or data["report_n"] != 100:
        raise ValueError("Expected five tasks with 20 paired report starts each")
    for slug, row in tasks.items():
        scores, heads = row["report"], row["heads"]
        if len(scores) != 3 or any(type(n) is not int or not 0 <= n <= 20 for n in scores):
            raise ValueError(f"Invalid report scores for {slug}")
        for i in (1, 2):
            same = heads[i] == heads[i - 1]
            if same == row["rounds"][i - 1]["promoted"] or (same and scores[i] != scores[i - 1]):
                raise ValueError(f"Inconsistent deployment record for {slug} round {i}")
    if data["report_total"] != list(map(sum, zip(*(r["report"] for r in tasks.values())))):
        raise ValueError("Totals do not match the per-task report")


def draw(data):
    check(data)
    fig = plt.figure(figsize=(14.5, 6.4), facecolor="white")
    fig.text(.028, .905, "Student success across two distillation rounds",
             fontsize=21, color=INK, weight="bold")
    fig.text(.028, .837, "MindPI teacher  /  SmolVLM2-2.2B student  /  Five LIBERO tasks"
             "  /  Unassisted evaluation", fontsize=13, color=SLATE)
    for y, color in ((.795, INK), (.117, GRID)):
        fig.add_artist(Line2D([.028, .972], [y, y], color=color, lw=1))

    fig.text(.028, .722, "All tasks", fontsize=15, color=INK, weight="bold")
    fig.text(.028, .672, "Successes on 100 held-out starts", fontsize=11.5, color=SLATE)
    chart = fig.add_axes([.064, .212, .255, .427])
    totals = data["report_total"]
    chart.set(xlim=(-.30, 2.30), ylim=(-4, 116), xticks=range(3), xticklabels=STAGES,
              yticks=range(0, 101, 25))
    chart.spines[:].set_visible(False)
    chart.tick_params(length=0, labelsize=10.5, colors=SLATE, pad=7)
    chart.grid(axis="y", color=GRID, lw=.9, linestyle="--")
    chart.fill_between(range(3), totals, color=TINT)
    chart.plot(range(3), totals, color=TEAL, lw=2.6, marker="o", ms=8)
    for i, n in enumerate(totals):
        chart.annotate(str(n), (i, n), xytext=(0, 10), textcoords="offset points",
                       ha="center", fontsize=15, weight="bold", color=TEAL,
                       bbox=dict(fc="white", ec="none", pad=.6))

    # A score tie after a promotion is different from the gate retaining a head.
    fig.text(.365, .722, "Successes by task", fontsize=15, color=INK, weight="bold")
    table = fig.add_axes([.365, .145, .607, .555], xlim=(0, 100), ylim=(0, 6.65))
    table.set_axis_off()
    styles = [
        dict(marker="o", color=SLATE, mfc="white"),
        dict(marker="o", color=TEAL, mfc=TEAL),
        dict(marker="D", color=VIOLET, mfc="white"),
    ]
    for x, label, style in zip((1, 28, 54), ("Initial head", "New head", "Previous head kept"),
                               styles, strict=True):
        table.plot(x, 6.25, ms=7, mew=1.7, **style)
        table.text(x + 2, 6.25, label, fontsize=11.5, va="center", color=INK)
    starts = (22, 48.5, 75)
    for start, stage in zip(starts, STAGES, strict=True):
        table.text(start, 5.45, stage, fontsize=12, color=INK, weight="bold", va="center")
    table.hlines(range(1, 6), 0, 100, color=GRID, lw=.8)
    for i, (slug, name) in enumerate(TASKS.items()):
        row = data["tasks"][slug]
        y = 4.5 - i
        table.text(0, y, name, fontsize=11.7, color=INK, va="center")
        for j, (x, n) in enumerate(zip(starts, row["report"], strict=True)):
            style = styles[0 if not j else 1 if row["rounds"][j - 1]["promoted"] else 2]
            end = x + 13 * n / 20
            table.plot([x, x + 13], [y, y], color=GRID, lw=2)
            table.plot([x, end], [y, y], color=style["color"], lw=2)
            table.plot(end, y, ms=7, mew=1.7, **style)
            table.text(x + 23.5, y, f"{n}/20", fontsize=11.7, color=style["color"],
                       ha="right", va="center", weight="bold")
    fig.text(.028, .046, "The gate selected heads on separate layouts. Each round uses the same "
             "20 starts per task. Retained heads reuse their previous scores.",
             color=SLATE, fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing verified results.json")
    dest = parser.parse_args().directory
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = draw(json.loads((dest / "results.json").read_text()))
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"learning.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
