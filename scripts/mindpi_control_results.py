"""Recompute the matched-budget comparisons from the 4090 run folders."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from mindpi_control_stats import COLUMNS, _cluster_stats, _paired, analyze


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare(rows, a, b):
    result = _paired([(r[a], r[b]) for r in rows])
    diffs = [
        sum(r[a] - r[b] for r in rows if r["seed"] == s) for s in sorted({r["seed"] for r in rows})
    ]
    result.update(_cluster_stats(diffs, len(rows)))
    return result


def previous(root, poster, dest):
    """Compare the original 100 layouts with identical warm starts, gate and training recipes."""
    plan = read(root / "plan.json")
    group = {"opd": poster, "demos": root / "demos", "weighted": root / "weighted"}
    paired_rows, summary, gate_rows, fixed = [], {}, [], []
    for slug, stages in plan["tasks"].items():
        ref = {}
        task_rows = [dict(task=slug, seed=s) for s in plan["exploratory"]]
        fixed_rows = [dict(task=slug, seed=s) for s in plan["gate"]]
        summary[slug] = {}
        for arm, folder in group.items():

            def check(s, split):
                assert s["task"] == slug and s["split"] == split
                assert s["successes"] == sum(r["success"] for r in s["episodes"])
                assert [r["seed"] for r in s["episodes"]] == plan[
                    split if split == "gate" else "exploratory"
                ]
                for r in s["episodes"]:
                    key = (r["first_input"], r["pool_sha256"])
                    assert ref.setdefault(r["seed"], key) == key
                    assert r["teacher_queries"] == 0 and r["checkpoint"] == s["checkpoint"]
                return s["successes"]

            d = folder / slug
            report = read(folder / "report.json")[slug]
            gate = [check(read(d / "gate/warm/summary.json"), "gate")]
            warm_hash = read(d / "gate/warm/summary.json")["checkpoint"]
            assert warm_hash == read(poster / "warm.json")[slug]["sha256"]
            active = ["warm"]
            for stage in stages:
                rnd = stage["round"]
                decision = read(folder / f"decisions{rnd}.json")[slug]
                scores = {}
                assert (
                    decision["incumbent"] == active[-1] and decision["incumbent_score"] == gate[-1]
                )
                for updates, seed in plan["candidates"]:
                    tag = f"r{rnd}_u{updates}_s{seed}"
                    obs = read(d / "gate" / tag / "summary.json")
                    scores[tag] = check(obs, "gate")
                    meta = decision["training"][tag]
                    assert meta["sha256"] == obs["checkpoint"]
                    assert (meta["updates"], meta["seed"]) == (updates, seed)
                    assert meta["demos"] + meta["corrections"] == stage["cumulative"]
                    if rnd == 2 and updates == 1600 and seed == 7:
                        for row, episode in zip(fixed_rows, obs["episodes"], strict=True):
                            assert row["seed"] == episode["seed"]
                            row[arm] = int(episode["success"])
                    if arm != "opd":
                        assert meta["corrections"] == 0
                    gate_rows.append(
                        dict(
                            task=slug,
                            arm=arm,
                            round=rnd,
                            candidate=tag,
                            labels=stage["cumulative"],
                            seed=seed,
                            updates=updates,
                            successes=scores[tag],
                            incumbent=gate[-1],
                            promoted=int(decision["chosen"] == tag),
                            sha256=obs["checkpoint"],
                        )
                    )
                best = max(scores, key=scores.get)
                use = scores[best] >= gate[-1] + 2
                active.append(best if use else active[-1])
                gate.append(scores[best] if use else gate[-1])
                assert decision["deployed"] == active[-1] and decision["deployed_score"] == gate[-1]
            assert active == report["tags"]
            for i, tag in enumerate(active):
                s = report["episodes"][tag]
                assert check(s, "report") == report["scores"][i]
                assert s["checkpoint"] == read(d / "gate" / tag / "summary.json")["checkpoint"]
                for row, r in zip(task_rows, s["episodes"], strict=True):
                    col = "warm" if i == 0 else arm + ("_r1" if i == 1 else "")
                    assert row.setdefault(col, int(r["success"])) == int(r["success"])
            summary[slug][arm] = dict(gate=gate, report=report["scores"], selected=active)
        assert len(set(v[0] for v in ref.values())) == 40
        paired_rows.extend(task_rows)
        fixed.extend(fixed_rows)
    totals = {
        arm: {
            part: [sum(s[arm][part][i] for s in summary.values()) for i in range(3)]
            for part in ("gate", "report")
        }
        for arm in group
    }
    assert totals["opd"]["report"] == [15, 41, 42]
    table(dest / "previous-100.csv", paired_rows)
    table(dest / "fixed-gate.csv", fixed)
    table(dest / "candidate-gates.csv", gate_rows)
    data = dict(
        totals=totals,
        tasks=summary,
        opd_vs_demos=compare(paired_rows, "opd", "demos"),
        opd_vs_weighted=compare(paired_rows, "opd", "weighted"),
        fixed_gate_1600_s7={
            "opd_vs_" + arm: compare(fixed, "opd", arm) for arm in ("demos", "weighted")
        },
    )
    dump(dest / "previous-100.json", data)
    print("Previous", totals)


def confirm(root, dest, primary=False):
    manifest = read(root / "locked/manifest.json")
    proof = read(root / "fresh/verified.json")
    arms = ["opd", "demos"] if primary else COLUMNS
    records = []
    if not primary:
        teacher_run = read(root / "teacher_eval/summary.json")
        assert teacher_run["split"] == "confirm" and teacher_run["starts"] == 250
        assert teacher_run["teacher"] == read(root / "teacher_recovery/summary.json")["teacher"]
    for slug, policies in manifest["arms"].items():
        rows = [dict(task=slug, seed=s) for s in manifest["seeds"]]
        if not primary:
            expected = read(root / "plan.json")["tasks"][slug][-1]["cumulative"]
            for name in ["opd_fixed", "weighted_fixed", "demos_fixed"]:
                meta = policies[name]
                assert (meta["labels"], meta["updates"], meta["seed"]) == (expected, 1600, 7)
        for name in arms:
            meta = policies[name]
            s = read(root / "locked" / slug / "confirm" / meta["file"] / "summary.json")
            assert s["head"] == meta["file"] and s["checkpoint"] == meta["sha256"]
            assert s["task"] == slug and s["split"] == "confirm" and s["teacher_queries"] == 0
            assert s["successes"] == sum(x["success"] for x in s["episodes"])
            for row, r in zip(rows, s["episodes"], strict=True):
                assert r["seed"] == row["seed"] and r["teacher_queries"] == 0
                assert (
                    r["checkpoint"] == meta["sha256"] and r["pool_sha256"] == proof[slug]["sha256"]
                )
                assert row.setdefault("first_input", r["first_input"]) == r["first_input"]
                assert r["student_queries"] == (r["native_steps"] + 15) // 16
                row[name] = int(r["success"])
                row[name + "_steps"] = r["native_steps"]
        assert len({r["first_input"] for r in rows}) == 50
        if not primary:
            teacher = teacher_run["tasks"][slug]
            for row, t in zip(rows, teacher["episodes"], strict=True):
                assert t["seed"] == row["seed"] and t["first_input"] == row["first_input"]
                assert t["pool_sha256"] == proof[slug]["sha256"]
                assert t["model_revision"] == teacher_run["teacher"]["model_revision"]
                assert t["teacher_queries"] == (t["native_steps"] + 15) // 16
                row.update(
                    teacher=int(t["success"]),
                    teacher_steps=t["native_steps"],
                    teacher_reference_calls=t["teacher_queries"],
                )
        records.extend(rows)
    assert len(records) == 250
    headline = compare(records, "opd", "demos")
    print("Primary", headline)
    if primary:
        return
    assert sum(r["teacher"] for r in records) == teacher_run["successes"]
    assert sum(r["teacher_reference_calls"] for r in records) == teacher_run["teacher_queries"]
    dump(dest / "teacher.json", {k: v for k, v in teacher_run.items() if k != "tasks"})
    for name in [
        "opd",
        "demos",
        "weighted",
        "opd_fixed",
        "weighted_fixed",
        "demos_fixed",
        "warm",
        "eight",
        "teacher",
    ]:
        print(name, sum(r[name] for r in records))
    tests = analyze(records)
    assert tests["opd_vs_demos"]["delta_pp"] == headline["delta_pp"]
    table(dest / "fresh-250.csv", records)
    dump(dest / "contrasts.json", tests)
    dump(dest / "fresh-layouts.json", proof)
    totals = {
        slug: {arm: sum(r[arm] for r in records if r["task"] == slug) for arm in [*arms, "teacher"]}
        for slug in manifest["arms"]
    }
    dump(dest / "counts.json", totals)


def check_budgets(root, poster, dest):
    """Verify the actual tensors used by the three arms, including repeated inputs."""
    import torch

    def pool(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    swaps, coverage = [], []
    for slug, stages in read(root / "plan.json")["tasks"].items():
        for stage in stages:
            rnd = stage["round"]
            p = Path(slug) / f"pool{rnd}.pt"
            assert sha(poster / p) == stage["pool_sha256"]
            original, demos, weighted = [
                pool(folder / p) for folder in (poster, root / "demos", root / "weighted")
            ]
            assert weighted["replay_groups"] == original["origins"]
            n = stage["cumulative"]
            assert demos["origins"] == weighted["origins"] == ["demo"] * n
            assert demos["rows"] == weighted["rows"]
            for k in ("x", "y"):
                assert torch.equal(demos[k], weighted[k])
                for i, origin in enumerate(original["origins"]):
                    assert torch.equal(original[k][i], demos[k][i]) == (origin == "demo")
            for k in ("mean", "scale"):
                for obj in (demos, weighted):
                    assert torch.equal(original["calibration"][k], obj["calibration"][k])
            for label in stage["replacements"]:
                i = label["slot"]
                a, b = original["rows"][i], demos["rows"][i]
                assert a["source"] == "correction" and b["source"] == "demo"
                assert (b["seed"], b["turn"]) == (label["seed"], label["turn"])
                swaps.append(
                    dict(
                        task=slug,
                        round=rnd,
                        slot=i,
                        opd_id=a["request_id"],
                        demo_id=b["request_id"],
                        opd_input=a["input_sha256"],
                        demo_input=b["input_sha256"],
                    )
                )
            unique = len({row["input_sha256"] for row in original["rows"]})
            assert unique == len({row["input_sha256"] for row in demos["rows"]})
            coverage.append(
                dict(
                    task=slug,
                    round=rnd,
                    rows=n,
                    unique=unique,
                    corrections=original["origins"].count("correction"),
                    opd_starts=len({row["seed"] for row in original["rows"]}),
                    demo_starts=len({row["seed"] for row in demos["rows"]}),
                )
            )
    assert (
        len(swaps) == len({r["opd_id"] for r in swaps}) == len({r["demo_id"] for r in swaps}) == 57
    )
    table(dest / "replacements.csv", swaps)
    table(dest / "budgets.csv", coverage)


def seed_results(root, dest, *, gate_only=False):
    checkpoints = {}
    for split, name, first in (("gate", "summary", 9300), ("report", "report", 9400)):
        if split == "report" and gate_only:
            return
        phases = []
        items = read(root / f"seedcheck/{name}.json")
        assert set(items) == {"7", "11", "23"}
        for seed, item in items.items():
            assert len(item["rows"]) == 100
            assert {(r["task"], r["seed"]) for r in item["rows"]} == {
                (task, scene)
                for task in read(root / "plan.json")["tasks"]
                for scene in range(first, first + 20)
            }
            for r in item["rows"]:
                shas = (r["opd_sha256"], r["weighted_sha256"])
                assert checkpoints.setdefault((r["task"], seed), shas) == shas
                phases.append(
                    dict(
                        split=split,
                        fit_seed=seed,
                        task=r["task"],
                        scene_seed=r["seed"],
                        opd=int(r["opd"]),
                        weighted=int(r["weighted"]),
                        opd_sha256=shas[0],
                        weighted_sha256=shas[1],
                    )
                )
        table(dest / f"seed-{split}.csv", phases)


def small_models(root, dest):
    small = {}
    for tag in ("mse500", "nll500"):
        with (root / tag / "paired.csv").open() as source:
            data = list(csv.DictReader(source))
        assert len(data) == len({(r["task"], r["seed"]) for r in data}) == 100
        summary = read(root / tag / "summary.json")
        rows = [
            {k: int(v) for k, v in r.items() if k in ("seed", "warm", "opd", "demos")} for r in data
        ]
        assert compare(rows, "opd", "demos") == summary["combined"]["opd_vs_demos"]
        assert compare(rows, "opd", "warm") == summary["combined"]["opd_vs_warm"]
        table(dest / (tag + ".csv"), data)
        design = read(root / tag / "design.json")["tasks"]
        assert sum(t["replaced"] + t["warm_rows"] for t in design.values()) == (
            121 if tag == "mse500" else 124
        )
        summary["control_design"] = design
        small[tag] = summary
    dump(dest / "500m.json", small)


def correction_check(root, dest):
    """One round on the original student's corrections only, conditional on archived data."""
    d = root / "corrections-only"
    gates, report, design = [read(d / (name + ".json")) for name in ("gates", "report", "design")]
    summary = {}
    entries = []
    with (dest / "fresh-250.csv").open() as stream:
        ref = {(r["task"], int(r["seed"])): r for r in csv.DictReader(stream)}
    for slug, item in design.items():
        n, k = item["initial"], item["added"]
        assert n >= 3 * k and len(item["opd"]) == len(item["demos"]) == k
        assert all("-r1-correction-" in key for key in item["opd"])
        rows = [
            dict(task=slug, seed=seed, warm=int(ref[slug, seed]["warm"]))
            for seed in range(10000, 10050)
        ]
        summary[slug] = dict(initial=n, added=k, warm=sum(r["warm"] for r in rows))
        for arm in ("opd", "demos"):
            dec = gates[arm][slug]
            assert dec["incumbent"] == "warm" and len(dec["candidates"]) == 3
            best = max(dec["candidates"], key=lambda x: x["successes"])
            chosen = (
                best["candidate"] if best["successes"] >= dec["incumbent_score"] + 2 else "warm"
            )
            assert dec["deployed"] == chosen
            for recipe in dec["training"].values():
                assert recipe["corrections"] == (k if arm == "opd" else 0)
                assert recipe["corrections"] + recipe["demos"] == n + k
            score = report[slug][arm]
            assert score["checkpoint"] == dec["deployed_sha256"] and score["head"] == chosen
            assert score["task"] == slug and score["split"] == "confirm"
            for row, ep in zip(rows, score["episodes"], strict=True):
                assert row["seed"] == ep["seed"] and ep["teacher_queries"] == 0
                assert ep["checkpoint"] == score["checkpoint"]
                assert ep["first_input"] == ref[slug, ep["seed"]]["first_input"]
                assert ep["pool_sha256"] == read(dest / "fresh-layouts.json")[slug]["sha256"]
                row[arm] = int(ep["success"])
                row[arm + "_steps"] = ep["native_steps"]
            assert sum(r[arm] for r in rows) == score["successes"]
            summary[slug][arm] = dict(
                deployed=chosen,
                gate=dec["deployed_score"],
                successes=score["successes"],
                sha256=score["checkpoint"],
                candidates=[c["successes"] for c in dec["candidates"]],
            )
        entries.extend(rows)
    assert len(entries) == 250 and sum(v["added"] for v in design.values()) == 24
    data = dict(
        tasks=summary,
        design=design,
        opd_vs_demos=compare(entries, "opd", "demos"),
        opd_vs_warm=compare(entries, "opd", "warm"),
        demos_vs_warm=compare(entries, "demos", "warm"),
    )
    table(dest / "corrections-only.csv", entries)
    dump(dest / "corrections-only.json", data)
    print("First round, no new full demonstrations", data["opd_vs_demos"])


def secondary(root, dest):
    recover = read(root / "teacher_recovery/summary.json")
    rows = [r for t in recover["tasks"].values() for r in t["episodes"]]
    assert len(rows) == 27 and all(r["prefix_verified"] and not r["student_success"] for r in rows)
    assert sum(r["success"] for r in rows) == recover["successes"]
    assert sum(len(r["accepted_turns"]) for r in rows) == 57
    table(
        dest / "recovery.csv",
        [
            {
                k: r[k]
                for k in [
                    "task",
                    "round",
                    "seed",
                    "student_steps",
                    "remaining_steps",
                    "horizon",
                    "correction_turn",
                    "prefix_verified",
                    "success",
                    "native_steps",
                    "teacher_chunks",
                    "new_teacher_queries",
                    "archived_request_id",
                    "correction_input",
                ]
            }
            for r in rows
        ],
    )
    print("Recoveries", recover["successes"], len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("poster", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--stage", choices=["previous", "primary", "all"], default="all")
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    if args.stage != "primary":
        check_budgets(args.root, args.poster, args.dest)
        previous(args.root, args.poster, args.dest)
        small_models(args.root, args.dest)
        seed_results(args.root, args.dest, gate_only=args.stage == "previous")
        dump(args.dest / "plan.json", read(args.root / "plan.json"))
        dump(args.dest / "policies.json", read(args.root / "locked/manifest.json")["arms"])
    if args.stage != "previous":
        confirm(args.root, args.dest, primary=args.stage == "primary")
    if args.stage == "all":
        secondary(args.root, args.dest)
        correction_check(args.root, args.dest)
