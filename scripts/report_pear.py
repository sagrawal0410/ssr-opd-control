"""Rebuild the report's PEAR label, timing and storage results from the poster run."""

import json
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _round(live, record, timeline):
    i = record["round"]
    pool = _read(live / f"r{i}_pool.json")
    requests = _read(live / f"r{i}_requests.json")
    demos = record["demos"]
    demo_calls = sum(d["turns"] for d in demos)
    corr_calls = sum(c["attempts"] for c in record["corrections"])
    student = requests["thresholds"]["n_states"]
    if (demo_calls != record["teacher_macros"] or student != record["student_macros"]
            or demo_calls + corr_calls != record["pear_calls"]
            or demo_calls != record["demo_pear_calls"] or corr_calls != record["corr_pear_calls"]
            or len(demos) != len(requests["demos"])
            or pool["states"] != pool["demonstration"] + pool["correction"]
            or pool["states"] != record["pool_states"]
            or pool["correction"] != record["pool_corrections"]
            or pool["demonstration"] * 4 < pool["states"] * 3):
        raise ValueError(f"Inconsistent PEAR counts in round {i}")
    events = ("start", "pear_start", "pear_done", "merge", "fit", "gate_start", "done")
    times = [timeline[f"r{i}_{e}"] for e in events]
    if times != sorted(times) or abs(times[-1] - times[0] - record["wall_seconds"]) > 1:
        raise ValueError(f"Inconsistent PEAR timeline in round {i}")
    start, query, received, merge, fit, gate, done = times
    return dict(
        round=i, states=pool["states"], demo_states=pool["demonstration"],
        retained=pool["correction"], demo_attempts=len(demos),
        demo_successes=sum(d["success"] for d in demos),
        demo_calls=demo_calls, correction_calls=corr_calls, calls=demo_calls + corr_calls,
        teacher_share=demo_calls / (demo_calls + student),
        practice_seconds=query - start, label_seconds=received - query,
        wait_seconds=merge - received, merge_seconds=fit - merge, fit_seconds=gate - fit,
        evaluation_seconds=done - gate, wall_seconds=done - start,
    )


def _stress(root):
    # The run stores percentiles and throughput summaries, not raw latency samples.
    records = _read(root / "stress/stress_summary.json")
    modes = ("solo", "scheduled", "unscheduled", "unscheduled_cpu")
    if sorted(r["mode"] for r in records) != sorted(modes):
        raise ValueError("Missing or duplicate scheduling mode")
    stress = {}
    for r in records:
        n, late = r["decisions"], r["deadline_misses"]
        if (r["fake"] or r["background_errors"] or r["period_ms"] != 800
                or r["deadline_ms"] != 100 or n != r["decision_response_ms"]["count"]
                or not 0 <= late <= n or n <= 0 or late / n != r["miss_fraction"]
                or (r["mode"] != "solo" and r["updates_per_hour"] <= 0)):
            raise ValueError(f"Invalid stress replay for {r['mode']}")
        stress[r["mode"]] = dict(
            decisions=n, misses=late, miss_rate=late / n,
            p99_ms=r["decision_response_ms"]["p99"], rounds=r["rounds_completed"],
            updates_per_hour=r["updates_per_hour"], swap_ms=r["swap_ms"]["p50"],
            deployment_seconds=r["round_latency_s"]["p50"],
        )
    return stress


def _storage(root):
    # Discrete columns stay in FP32. INT8 also stores one FP32 scale per row.
    extras = root / "extras"
    results = {}
    for fmt in ("fp32", "fp16", "int8"):
        if fmt == "fp32":
            path, arm = root / "fair/eval_g2_summary.json", "demo_fresh_s7"
            size = _read(extras / "demo32_fp16.pt.json")["dim"] * 4
        else:
            path, arm = extras / f"eval_{fmt}_summary.json", f"demo32_{fmt}_s7"
            meta = _read(extras / f"demo32_{fmt}.pt.json")
            exact = meta["exact_columns"]
            continuous = meta["dim"] - exact
            size = 4 * exact + (2 * continuous if fmt == "fp16" else continuous + 4)
            if (meta["mode"] != fmt or meta["states"] != 32
                    or size != meta["stored_bytes_per_state"]
                    or results["fp32"]["bytes_per_state"] != meta["fp32_bytes_per_state"]):
                raise ValueError(f"Inconsistent replay size for {fmt}")
        rows = [r for r in _read(path) if r["arm"]["name"] == arm]
        if (sorted(r["case"]["trial_id"] for r in rows) != list(range(10, 30))
                or any(r["case"]["task_id"] != 1 or r["teacher_calls"] or not r["complete"]
                       or type(r["success"]) is not bool for r in rows)):
            raise ValueError(f"Expected 20 unassisted Object1 selection starts for {fmt}")
        results[fmt] = dict(bytes_per_state=size, mib_per_1000=size * 1000 / 2**20,
                            successes=sum(r["success"] for r in rows), starts=len(rows))
    return results


def pear_system(assets: Path, pear_p2: list) -> dict:
    root = assets / "full-system-4090"
    live = root / "live"
    events = _lines(live / "timeline.jsonl")
    timeline = {e["event"]: e["t"] for e in events}
    records = _lines(live / "rounds.jsonl")
    if (len(timeline) != len(events) or [r["round"] for r in records] != [1, 2]
            or [r["round"] for r in pear_p2] != [0, 1, 2]):
        raise ValueError("Unexpected PEAR rounds or duplicate events")
    for r, score in zip(records, pear_p2[1:]):
        if r["deployed_30_49"] != f"{score['report']}/20":
            raise ValueError("PEAR report starts differ from the deployment log")
    rounds = [_round(live, r, timeline) for r in records]
    totals = {k: sum(r[k] for r in rounds) for k in (
        "demo_attempts", "demo_successes", "calls", "demo_calls", "correction_calls",
        "fit_seconds", "label_seconds", "evaluation_seconds", "wait_seconds",
    )}
    totals["elapsed_seconds"] = timeline["r2_done"] - timeline["r1_start"]
    stress = _stress(root)
    s, u = stress["scheduled"], stress["unscheduled"]
    totals["retained_throughput"] = s["updates_per_hour"] / u["updates_per_hour"]
    totals["p99_added_ms"] = s["p99_ms"] - stress["solo"]["p99_ms"]
    return dict(rounds=rounds, totals=totals, stress=stress, storage=_storage(root))


def pear_markdown(system) -> list[str]:
    t, rounds = system["totals"], system["rounds"]
    lines = [
        "", "### PEAR supervision and elapsed time", "",
        "| Round | Demo states | Corrections retained | PEAR calls | Teacher action share | "
        "Fit (s) | Round (min) |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rounds:
        lines.append(
            f"| {r['round']} | {r['demo_states']} | {r['retained']} | {r['calls']} | "
            f"{r['teacher_share']:.1%} | {r['fit_seconds']} | {r['wall_seconds']/60:.1f} |"
        )
    lines += [
        "", f"PEAR completed {t['demo_successes']}/{t['demo_attempts']} requested demonstrations. "
        f"These attempts used {t['demo_calls']} of {t['calls']} calls. The final pool retained "
        f"{rounds[-1]['retained']} of {t['correction_calls']} requested corrections. "
        "Teacher share counts actions during practice and demonstrations.", "",
        f"The recorded run took {t['elapsed_seconds']/60:.0f} minutes including the gap between "
        f"rounds. Fitting used {t['fit_seconds']} seconds, evaluation "
        f"{t['evaluation_seconds']/60:.0f} minutes, labeling {t['label_seconds']/60:.0f} minutes "
        f"and waiting for other work {t['wait_seconds']/60:.0f} minutes.",
        "", "### Scheduling on the RTX 4090", "",
        "The stress test replayed teacher delays and issued one decision every 800 ms. "
        "Latency and throughput come from the archived hardware summaries.", "",
        "| Mode | Over 100 ms | Miss rate | p99 (ms) | Updates/h | Rounds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, row in system["stress"].items():
        lines.append(
            f"| {mode} | {row['misses']}/{row['decisions']} | {row['miss_rate']:.1%} | "
            f"{row['p99_ms']:.1f} | {row['updates_per_hour']:,.0f} | {row['rounds']} |"
        )
    s, u = system["stress"]["scheduled"], system["stress"]["unscheduled"]
    lines += [
        "", f"Scheduling retained {t['retained_throughput']:.0%} of unscheduled GPU throughput. "
        f"Latency at p99 increased {t['p99_added_ms']:.1f} ms over inference alone. "
        f"Median label-to-deployment time rose from {u['deployment_seconds']:.1f} to "
        f"{s['deployment_seconds']:.1f} s. The median scheduled swap took {s['swap_ms']:.1f} ms.",
        "", "### Replay storage", "",
        "Each format used one fit on the same 32 PEAR states.", "",
        "| Format | MiB per 1,000 rows | Selection successes |", "|---|---:|---:|",
    ]
    for fmt, r in system["storage"].items():
        lines.append(
            f"| {fmt.upper()} | {r['mib_per_1000']:.2f} | {r['successes']}/{r['starts']} |"
        )
    return lines
