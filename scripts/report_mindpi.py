"""Recompute the report's MindPI gates, label counts and rescue outcomes offline."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

CHUNK = 16  # Native robot steps per MindPI turn


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _grid(rows, keys, expected, name):
    seen = {tuple(r[k] for k in keys) for r in rows}
    _require(len(rows) == len(seen) and seen == expected, f"Invalid {name} grid or duplicate")


def _small_student(control, original, tasks):
    refs = _read(control / "500m.json")
    low = _read(original / "lowdata_report.json")["tasks"]
    full = _read(original / "final_report.json")["tasks"]
    eight = {
        k: sum(full[t][k] for t in tasks) for k in ("demo_states", "eval_demos_nll", "eval_total")
    }
    splits = {"eval": range(6000, 6010), "replication": range(8100, 8110)}
    expected = {(t, s, str(i)) for t in tasks for s, seeds in splits.items() for i in seeds}
    results = {}
    for method in ("mse", "nll"):
        ref = refs[method + "500"]
        rows = _rows(control / f"{method}500.csv")
        _grid(rows, ("task", "split", "seed"), expected, method)
        columns = ("warm", "demos", "opd")
        _require(all(r[k] in ("0", "1") for r in rows for k in columns), "Invalid 500M outcome")
        design = ref["control_design"]
        for task in tasks:
            branch = low[task]["branches"][method][1]
            _require(
                branch["demo_states"] == design[task]["warm_rows"]
                and branch["corr_states"] == design[task]["replaced"],
                f"500M label mismatch on {task}",
            )
        corrections = sum(design[t]["replaced"] for t in tasks)
        budget = sum(design[t]["warm_rows"] for t in tasks) + corrections
        counts = dict(rows=budget, corrections=corrections)
        for split in ("combined", *splits):
            subset = [r for r in rows if split == "combined" or r["split"] == split]
            scores = {k: sum(int(r[k]) for r in subset) for k in columns}
            scores["n"] = len(subset)
            _require(all(ref[split][k] == v for k, v in scores.items()), f"500M {split} mismatch")
            counts[split] = scores
        results[method] = counts
    return results, eight


def _gates(poster, control, design, tasks):
    """Apply the original +2 gate, preserving candidate order on ties."""
    ref = _read(poster / "results.json")
    gate = _rows(poster / "gate.csv")
    report = _rows(poster / "paired-report.csv")
    policies = _read(control / "policies.json")
    _require(design["deploy_gain"] == 2 and design["rounds"] == 2, "Unexpected gate rule")
    candidates = [[f"r{i}_u{u}_s{s}" for u, s in design["candidates"]] for i in (1, 2)]
    heads = ["warm", *candidates[0], *candidates[1]]
    splits = design["splits"]
    _grid(
        gate,
        ("task", "head", "seed"),
        {(t, h, str(i)) for t in tasks for h in heads for i in splits["gate"]},
        "selection",
    )
    _grid(
        report,
        ("task", "seed"),
        {(t, str(i)) for t in tasks for i in splits["report"]},
        "evaluation",
    )
    scores = Counter()
    for row in gate:
        _require(row["success"] in ("0", "1"), "Invalid selection outcome")
        scores[row["task"], row["head"]] += int(row["success"])
    per_task = {}
    for t in tasks:
        recorded = ref["tasks"][t]
        chosen = ["warm"]
        for i, options in enumerate(candidates):
            _require(
                {h: scores[t, h] for h in options}
                == recorded["rounds"][i]["candidate_gate_scores"],
                f"Candidate score mismatch on {t}",
            )
            best = max(options, key=lambda h: scores[t, h])
            gain = scores[t, best] - scores[t, chosen[-1]]
            chosen.append(best if gain >= design["deploy_gain"] else chosen[-1])
        selection = [scores[t, h] for h in chosen]
        evaluation = []
        rows = [r for r in report if r["task"] == t]
        for stage, head in zip(("warm", "r1", "r2"), chosen):
            _require(
                all(
                    r[stage + "_head"] == head and r[stage + "_success"] in ("0", "1") for r in rows
                ),
                f"Wrong deployed head or outcome on {t}",
            )
            evaluation.append(sum(int(r[stage + "_success"]) for r in rows))
        _require(
            selection == recorded["gate"]
            and evaluation == recorded["report"]
            and chosen[-1] == policies[t]["opd"]["checkpoint"],
            f"Gate mismatch on {t}",
        )
        per_task[t] = dict(heads=chosen, selection=selection, report=evaluation)
    used = {
        arm: sum(policies[t][arm]["labels"] for t in tasks)
        for arm in ("warm", "opd", "demos", "weighted")
    }
    totals = {
        k: [sum(v[k][i] for v in per_task.values()) for i in range(3)]
        for k in ("selection", "report")
    }
    rounds = [r for task in ref["tasks"].values() for r in task["rounds"]]
    return dict(
        **totals,
        tasks=per_task,
        used_rows=used,
        attempted_demos=sum(r["attempted_demos"] for r in rounds),
        new_demos=sum(r["successful_demos"] for r in rounds),
    )


def _recovery(poster, control, horizons, gate):
    requests = _rows(poster / "teacher-requests.csv")
    corrections = [r for r in requests if r["source"] == "correction"]
    demo = [r for r in requests if r["source"] == "demo"]

    def episode(r):
        return r["task"], r["round"], r["seed"]

    gate.update(
        corrections=len(corrections),
        demo_rows=gate["used_rows"]["warm"] + len(demo),
    )
    gate["pool_rows"] = gate["demo_rows"] + len(corrections)
    budgets = [r for r in _rows(control / "budgets.csv") if r["round"] == "2"]
    _require(
        len(demo) + len(corrections) == len(requests)
        and len({episode(r) for r in demo}) == gate["new_demos"] == gate["attempted_demos"]
        and len({r["request_id"] for r in requests}) == len(requests)
        and sum(int(r["rows"]) for r in budgets) == gate["pool_rows"]
        and sum(int(r["corrections"]) for r in budgets) == len(corrections),
        "Teacher request budget mismatch",
    )
    # Each MindPI turn executes up to 16 native steps. Recovery starts at the first query.
    grouped = defaultdict(list)
    for r in corrections:
        grouped[episode(r)].append(r)
    trials = _rows(control / "recovery.csv")
    _grid(trials, ("task", "round", "seed"), set(grouped), "recovery")
    late = sum(2 * int(r["turn"]) * CHUNK > horizons[r["task"]] for r in corrections)
    groups = {key: dict(n=0, successes=0) for key in ("early", "late")}
    for r in trials:
        first = min(grouped[episode(r)], key=lambda x: int(x["turn"]))
        horizon = horizons[r["task"]]
        remaining = horizon - int(first["turn"]) * CHUNK
        _require(
            r["prefix_verified"] == "True"
            and r["success"] in ("True", "False")
            and r["archived_request_id"] == first["request_id"]
            and r["correction_input"] == first["input_sha256"]
            and r["correction_turn"] == first["turn"]
            and int(r["student_steps"]) == horizon - remaining
            and int(r["student_steps"]) < int(r["native_steps"]) <= horizon
            and int(r["horizon"]) == horizon
            and int(r["remaining_steps"]) == remaining,
            "Inconsistent recovery prefix",
        )
        group = groups["early" if 2 * remaining >= horizon else "late"]
        group["n"] += 1
        group["successes"] += r["success"] == "True"
    return dict(**groups, late_requests=late, requests=len(corrections))


def mindpi_extras(assets: Path):
    poster = assets / "mindpi-poster-20261211"
    control = assets / "mindpi-control-20261211"
    design = _read(poster / "design.json")
    horizons = {t["slug"]: t["horizon"] for t in design["tasks"]}
    small, eight = _small_student(control, assets / "mindpi-multitask-20261208", horizons)
    gate = _gates(poster, control, design, horizons)
    recovery = _recovery(poster, control, horizons, gate)
    return dict(student500=small, eight_demo500=eight, gate=gate, recovery=recovery)


def mindpi_markdown(extras):
    g, rec = extras["gate"], extras["recovery"]
    used = g["used_rows"]
    early, late = rec["early"], rec["late"]
    rows = [
        "",
        "## MindPI deployment and teacher recovery",
        "",
        "The original 2.2B study used 100 selection starts and 100 separate evaluation starts. "
        "Only the selection scores determined deployments.",
        "",
        "| Split | Initial | Round 1 | Round 2 |",
        "|---|---:|---:|---:|",
        "| Selection | " + " | ".join(map(str, g["selection"])) + " |",
        "| Evaluation | " + " | ".join(map(str, g["report"])) + " |",
        "",
        f"MindPI completed {g['new_demos']}/{g['attempted_demos']} demonstrations. "
        f"The pool grew from {used['warm']} to {g['pool_rows']} rows, including "
        f"{g['demo_rows']} demonstration states and {g['corrections']} corrections. "
        f"The selected heads used {used['opd']} rows for OPD, {used['demos']} for uniform demos "
        f"and {used['weighted']} for weighted demos.",
        "",
        f"MindPI rescued {early['successes']}/{early['n']} practice failures with at least half "
        f"the steps left and {late['successes']}/{late['n']} with less. Across all requests, "
        f"{rec['late_requests']}/{rec['requests']} corrections came after halfway. "
        "Assisted recoveries are separate from student scores.",
        "",
        "## Table 2 · 500M student on 100 starts",
        "",
        "| Objective | Training rows | Initial | Extra demo labels | Corrections |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in (("mse", "DAgger-style MSE"), ("nll", "Two-draw NLL")):
        branch = extras["student500"][method]
        s = branch["combined"]
        rows.append(f"| {label} | {branch['rows']} | {s['warm']} | {s['demos']} | {s['opd']} |")
    nll, eight = extras["student500"]["nll"], extras["eight_demo500"]
    orig, rep = nll["eval"], nll["replication"]
    rows.extend(
        [
            "",
            f"With {nll['corrections']} corrections, NLL improved from {orig['warm']} to "
            f"{orig['opd']}/{orig['n']} on the original layouts and from {rep['warm']} to "
            f"{rep['opd']}/{rep['n']} on new layouts. Eight demonstrations per task reached "
            f"{eight['eval_demos_nll']}/{eight['eval_total']} on the original layouts using "
            f"{eight['demo_states']} rows. The correction run used "
            f"{1 - nll['rows'] / eight['demo_states']:.1%} fewer rows.",
        ]
    )
    return rows
