"""Recompute the MindPI and PEAR results from the committed episode records.

Runs offline with Python 3.10+. No model training or simulation is performed.
"""

import argparse
import csv
import json
from pathlib import Path

from mindpi_control_results import compare
from mindpi_control_stats import COLUMNS, analyze
from report_mindpi import mindpi_extras, mindpi_markdown
from report_pear import pear_markdown, pear_system

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
TASKS = {
    "object1_cream_cheese": "Cream cheese",
    "object0_soup": "Alphabet soup",
    "object2_salad_dressing": "Salad dressing",
    "spatial0_bowl_between": "Bowl onto plate",
    "goal0_open_middle_drawer": "Middle drawer",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def episodes(path, columns):
    """Check the complete paired grid before computing any statistic."""
    seen = set()
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            task, seed = row["task"], int(row["seed"])
            valid = task in TASKS and 10000 <= seed < 10050 and (task, seed) not in seen
            check(valid, f"{path.name} line {i} has an unknown or duplicate task/seed")
            seen.add((task, seed))
            for key in columns:
                check(row[key] in ("0", "1"), f"{path.name} line {i} has invalid {key}")
            rows.append(dict(task=task, seed=seed, **{key: int(row[key]) for key in columns}))
    check(len(rows) == 250, f"{path.name} must contain 250 distinct paired layouts")
    return rows


def counts(rows, columns, contrasts):
    task_counts = {
        task: {key: sum(r[key] for r in rows if r["task"] == task) for key in columns}
        for task in TASKS
    }
    totals = {key: sum(task[key] for task in task_counts.values()) for key in columns}
    return dict(n=len(rows), tasks=task_counts, totals=totals, contrasts=contrasts)


def mindpi(root):
    columns = [*COLUMNS, "teacher"]
    rows = episodes(root / "fresh-250.csv", columns)
    full = counts(rows, columns, analyze(rows))
    # Recalculate from binary outcomes first. The published tables serve as checks only.
    check(full["tasks"] == read(root / "counts.json"), "MindPI task counts differ from publication")
    check(full["contrasts"] == read(root / "contrasts.json"), "MindPI paired statistics differ")
    small = episodes(root / "corrections-only.csv", ["warm", "opd", "demos"])
    baseline = {(r["task"], r["seed"]): r["warm"] for r in rows}
    check(
        all(r["warm"] == baseline[r["task"], r["seed"]] for r in small),
        "Correction check used a different initial student",
    )
    contrasts = {
        f"{a}_vs_{b}": compare(small, a, b)
        for a, b in [("opd", "demos"), ("opd", "warm"), ("demos", "warm")]
    }
    published = read(root / "corrections-only.json")
    check(all(published[k] == v for k, v in contrasts.items()), "Correction statistics differ")
    ablation = counts(small, ["warm", "opd", "demos"], contrasts)
    for task, scores in ablation["tasks"].items():
        ref = published["tasks"][task]
        check(
            scores
            == {
                "warm": ref["warm"],
                "opd": ref["opd"]["successes"],
                "demos": ref["demos"]["successes"],
            },
            f"Correction counts differ for {task}",
        )
    return full, ablation


def report_count(path, arm):
    cases = [row for row in read(path) if row["arm"]["name"] == arm]
    check(
        sorted(r["case"]["trial_id"] for r in cases) == list(range(30, 50)),
        f"{path.name} requires each of starts 30–49 once for {arm}",
    )
    check(
        all(
            r["case"]["task_id"] == 1
            and r["complete"]
            and r["teacher_calls"] == 0
            and type(r["success"]) is bool
            for r in cases
        ),
        f"{path.name} contains incomplete, assisted or invalid episodes",
    )
    return sum(r["success"] for r in cases)


def pear(assets):
    """Replay the +2 deployment rule. Retain gate and reused report splits separately."""
    live = assets / "full-system-4090" / "live"
    lines = (live / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
    rounds = [json.loads(line) for line in lines]
    check([r["round"] for r in rounds] == [1, 2], "Expected PEAR rounds 1 and 2")
    current = rounds[0]["gate"]["candidates"][0]["current"]
    warm = assets / "multi-budget-opd" / "evaluations" / "warm-22b.json"
    report = report_count(warm, "forward_kl")
    result = [
        dict(round=0, policy="warm18", gate=current, report=report, combined=current + report)
    ]
    for record in rounds:
        i = record["round"]
        gate = read(live / f"r{i}_gate.json")
        check(gate == record["gate"], f"Round {i} gate log mismatch")
        for c in gate["candidates"]:
            gained, lost = set(c["gained"]), set(c["lost"])
            check(
                c["starts"] == 20
                and c["current"] == current
                and (gained | lost) <= set(range(10, 30))
                and gained.isdisjoint(lost)
                and c["successes"] == current + len(gained) - len(lost),
                f"Inconsistent gate outcomes in round {i}",
            )
        best = max(gate["candidates"], key=lambda c: c["successes"])
        check(
            best["successes"] >= current + 2
            and gate["deploy"] is True
            and record["deployed"] is True
            and gate["chosen"] == best["candidate"],
            f"Invalid promotion in round {i}",
        )
        current = best["successes"]
        policy = Path(best["candidate"]).name
        report = report_count(live / f"r{i}_report_30_49_summary.json", policy)
        check(
            record["deployed_val_10_29"] == f"{current}/20"
            and record["deployed_30_49"] == f"{report}/20",
            f"Round {i} score mismatch",
        )
        result.append(
            dict(round=i, policy=policy, gate=current, report=report, combined=current + report)
        )
    return result


def comparison_svg(data):
    """Display both comparisons on the same absolute 0–100% scale."""
    full, small = data["mindpi"], data["corrections_only"]
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 426" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">MindPI student success across five LIBERO tasks</title>',
        '<desc id="desc">Percent of 250 starts solved unassisted, on a zero to 100% scale. '
        "The one-round ablation reuses the same starts.</desc>",
        '<rect width="840" height="426" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#152d36" font-size="16">',
        '<text x="25" y="34" font-size="23" font-weight="bold">'
        "Student success on 250 starts</text>",
        '<text x="25" y="62" fill="#516372">MindPI teacher · SmolVLM2-2.2B student · '
        "50 paired starts per task · No teacher assistance</text>",
    ]
    groups = [
        (
            95,
            "Two rounds · 299 training rows available",
            full,
            [
                ("warm", "Initial student"),
                ("demos", "Demos only"),
                ("opd", "Demos + OPD"),
                ("weighted", "Weighted demos"),
            ],
        ),
        (
            294,
            "One round · 76 initial rows + 24 labels",
            small,
            [("demos", "Extra demo labels"), ("opd", "Only corrections added")],
        ),
    ]
    for y, title, experiment, labels in groups:
        text.append(f'<text x="25" y="{y}" font-weight="bold">{title}</text>')
        for key, label in labels:
            y += 37
            n = experiment["totals"][key]
            fraction = n / experiment["n"]
            color = {"opd": "#006f73", "warm": "#617682"}.get(key, "#614698")
            text.extend(
                [
                    f'<text x="25" y="{y}">{label}</text>',
                    f'<rect x="220" y="{y - 15}" width="440" height="19" fill="#eaf0f2"/>',
                    f'<rect x="220" y="{y - 15}" width="{440 * fraction:.1f}" '
                    f'height="19" fill="{color}"/>',
                    f'<text x="812" y="{y}" text-anchor="end" font-weight="bold">'
                    f"{n}/250 ({fraction:.1%})</text>",
                ]
            )
    text.append(
        '<text x="25" y="404" font-size="14" fill="#516372">All bars run from 0 to 100%. '
        "The one-round check reuses the same layouts and is exploratory.</text></g></svg>"
    )
    return "\n".join(text) + "\n"


def markdown(data):
    full = data["mindpi"]
    t = full["totals"]
    warm = full["contrasts"]["opd_vs_warm"]
    gains = full["contrasts"]["opd_vs_demos"]["tasks"]
    columns = ["warm", "demos", "weighted", "opd", "teacher"]
    output = [
        "# Act on the Fly · Reproduced results",
        "",
        "This offline analysis recomputes published outcomes from archived LIBERO records. "
        "It runs no training, teacher inference or new simulations.",
        "",
        "![Student success on the same 250 starts](comparison.svg)",
        "",
        "## Table 1 · MindPI on five tasks",
        "",
        "Each student acted alone on the same 50 layouts per task. MindPI ran separately.",
        "",
        "| Task | Initial | Demos | Weighted demos | Distributional OPD | Teacher |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for title, scores in [
        *((v, full["tasks"][k]) for k, v in TASKS.items()),
        ("Total", full["totals"]),
    ]:
        line = " | ".join(str(scores[key]) for key in columns)
        output.append(f"| {title} | {line} |")
    output += [
        "| Success | " + " | ".join(f"{t[key]/full['n']:.1%}" for key in columns) + " |",
        "",
        f"Relative to the initial student, OPD gained {warm['wins']} starts and lost "
        f"{warm['losses']}. Eight full demonstrations per task solved {t['eight']}/{full['n']} "
        "at a different label budget.",
        "",
        "### Where did the policies differ?",
        "",
        "| Task | Only OPD succeeded | Only uniform demos succeeded |",
        "|---|---:|---:|",
    ]
    for task, title in TASKS.items():
        output.append(f"| {title} | {gains[task]['wins']} | {gains[task]['losses']} |")
    output += [
        "",
        "### Corrections at matched training budgets",
        "",
        "| Comparison | OPD vs demos | Wins / losses | Gap (percentage points) |",
        "|---|---:|---:|---:|",
    ]
    for label, experiment, key in [
        ("Two rounds, uniform demos (primary)", full, "opd_vs_demos"),
        ("Two rounds, matched replay", full, "opd_vs_weighted"),
        ("Fixed fit, uniform demos", full, "opd_fixed_vs_demos_fixed"),
        ("Fixed fit, matched replay", full, "opd_fixed_vs_weighted_fixed"),
        ("One round, 24 new labels", data["corrections_only"], "opd_vs_demos"),
    ]:
        c = experiment["contrasts"][key]
        output.append(
            f"| {label} | {c['left_successes']} vs {c['right_successes']} | "
            f"{c['wins']} / {c['losses']} | {c['delta_pp']:+.1f} |"
        )
    output += [
        "",
        "All comparisons pair the same 250 starts. Replay weighting reversed the ranking. "
        "The deployment gate could keep an earlier head. The fixed fits used all rows at "
        "1,600 updates and seed 7. The one-round check reuses the same evaluation starts.",
    ]
    output.extend(mindpi_markdown(data["mindpi_extras"]))
    output.extend(
        [
            "",
            "## PEAR poster experiment · Object1",
            "",
            "The gate promotes a candidate with at least two additional successes. "
            "Development reused the report split. The combined total includes gate layouts.",
            "",
            "| Round | Policy | Gate (10–29) | Report (30–49) | Combined |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for r in data["pear_p2"]:
        output.append(
            f"| {r['round']} | {r['policy']} | {r['gate']}/20 | "
            f"{r['report']}/20 | {r['combined']}/40 |"
        )
    output.extend(pear_markdown(data["pear_system"]))
    output.extend(["", "[Machine-readable counts and paired statistics](results.json)", ""])
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/reproduced"),
        help="Output directory (default: %(default)s)",
    )
    out = parser.parse_args().out
    try:
        full, small = mindpi(ASSETS / "mindpi-control-20261211")
        data = dict(mindpi=full, corrections_only=small, pear_p2=pear(ASSETS))
        data["pear_system"] = pear_system(ASSETS, data["pear_p2"])
        data["mindpi_extras"] = mindpi_extras(ASSETS)
        files = {
            "results.json": json.dumps(data, indent=2, allow_nan=False) + "\n",
            "comparison.svg": comparison_svg(data),
            "README.md": markdown(data),
        }
        out.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            target = out / name
            if target.exists() and target.read_text(encoding="utf-8") != body:
                parser.error(f"Refusing to overwrite {target}. Choose another --out folder.")
        for name, body in files.items():
            (out / name).write_text(body, encoding="utf-8")
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        parser.error(f"Could not reproduce the results. {exc}")
    print("Validation passed. Recomputed from recorded LIBERO outcomes and hardware logs.")
    for split in ("gate", "report"):
        curve = " -> ".join(f"{r[split]}/20" for r in data["pear_p2"])
        print(f"PEAR {split:6}   {curve}")
    stress = data["pear_system"]["stress"]
    print(f"Deadline misses   {stress['unscheduled']['misses']} -> "
          f"{stress['scheduled']['misses']} of {stress['scheduled']['decisions']}")
    t = full["totals"]
    print(f"MindPI 2.2B / 250   initial {t['warm']}   demos {t['demos']}   "
          f"weighted {t['weighted']}   OPD {t['opd']}   teacher {t['teacher']}")
    for method, branch in data["mindpi_extras"]["student500"].items():
        counts = branch["combined"]
        print(f"MindPI 500M {method.upper()} / 100   initial {counts['warm']}   "
              f"demos {counts['demos']}   corrections {counts['opd']}")
    print(f"Report written to {out / 'README.md'}")


if __name__ == "__main__":
    main()
