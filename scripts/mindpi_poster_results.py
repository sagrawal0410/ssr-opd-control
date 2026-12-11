"""Verify the P2 rollout summaries and export small, paired, auditable results."""

import argparse
import csv
import hashlib
import json
from math import comb
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changes(before, after):
    pairs = list(zip(before, after, strict=True))
    gained = sum(b and not a for a, b in pairs)
    lost = sum(a and not b for a, b in pairs)
    n = gained + lost
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
    return dict(gained=gained, lost=lost, unchanged=len(pairs) - n, paired_exact_two_sided=p)


def export(root, destination):
    design = read(root / "design.json")
    teacher = read(root / "server/teacher/model.json")
    encoder = read(root / "encoder.json")
    final = read(root / "report.json")
    overall = [[], [], []]
    counts = [0, 0, 0]
    records, tasks, requests, gate_rows = [], {}, {}, []
    expected_requests = 0
    for task in design["tasks"]:
        slug = task["slug"]
        d = root / slug
        heads = ["warm"]
        gate_scores, per_round = [], []
        initial = {}
        checkpoint_hashes = {}

        def read_episodes(stage, tag):
            s = read(d / stage / tag / "summary.json")
            if tag not in checkpoint_hashes:
                checkpoint_hashes[tag] = sha(d / (tag + ".pt"))
            assert (s["task"], s["stage"], s["head"], s["checkpoint"]) == (
                slug,
                stage,
                tag,
                checkpoint_hashes[tag],
            )
            rows = s["episodes"]
            split = "practice" if stage.startswith("practice") else stage
            assert [r["seed"] for r in rows] == design["splits"][split]
            pool_sha = sha(root / "pools" / f"{slug}_{split}.npy")
            for r in rows:
                assert r["teacher_queries"] == 0 and r["pool_sha256"] == pool_sha
                assert 0 < r["native_steps"] <= task["horizon"]
                assert r["student_queries"] == (r["native_steps"] + 15) // 16
                assert r["checkpoint"] == checkpoint_hashes[tag]
                assert initial.setdefault(r["seed"], r["first_input"]) == r["first_input"]
            assert sum(r["success"] for r in rows) == s["successes"]
            return rows

        def score(tag):
            rows = read_episodes("gate", tag)
            gate_rows.extend(
                dict(
                    task=slug,
                    head=tag,
                    seed=r["seed"],
                    success=int(r["success"]),
                    native_steps=r["native_steps"],
                )
                for r in rows
            )
            return sum(r["success"] for r in rows)

        gate_scores.append(score("warm"))
        requests[slug] = []
        for rnd in (1, 2):
            decision = read(d / f"decision{rnd}.json")
            collection = read(d / f"collection{rnd}.json")
            req = read(d / f"requests{rnd}.json")
            requests[slug].append(req)
            assert heads[-1] == decision["incumbent"] == collection["incumbent"]
            practice = read_episodes(f"practice{rnd}", heads[-1])
            assert [(r["seed"], r["success"]) for r in practice] == [
                (r["seed"], r["success"]) for r in req["episodes"]
            ]
            failed = {r["seed"] for r in practice if not r["success"]}
            assert set(req["demos"]) <= failed
            assert [r["seed"] for r in collection["demos"]] == req["demos"]
            assert len(req["demos"]) <= design["demo_budgets"][rnd - 1]
            for r in collection["corrections"]:
                assert r["seed"] in failed - set(req["demos"])
                assert r["score"] > req["thresholds"]["tau_corr_remaining"]
            assert collection["demo_share"] >= 0.75
            assert collection["pool_sha256"] == sha(d / f"pool{rnd}.pt")
            prev_n = (
                per_round[-1]["pool_states"]
                if per_round
                else read(root / "warm.json")[slug]["demos"]
            )
            assert collection["total"] == prev_n + len(collection["corrections"]) + sum(
                r["teacher_queries"] for r in collection["demos"] if r["success"]
            )
            expected_requests += collection["queries"]
            candidates = {r["candidate"]: score(r["candidate"]) for r in decision["candidates"]}
            assert candidates == {r["candidate"]: r["successes"] for r in decision["candidates"]}
            if collection["added"]:
                assert list(candidates) == [f"r{rnd}_u{u}_s{s}" for u, s in design["candidates"]]
            for tag in candidates:
                assert decision["training"][tag]["sha256"] == checkpoint_hashes[tag]
            best = max(candidates, key=candidates.get) if candidates else None
            deploy = (
                best is not None and candidates[best] >= gate_scores[-1] + design["deploy_gain"]
            )
            heads.append(best if deploy else heads[-1])
            gate_scores.append(candidates[best] if deploy else gate_scores[-1])
            assert (
                decision["deployed"] == heads[-1] and decision["deployed_score"] == gate_scores[-1]
            )
            assert decision["deploy"] == deploy
            per_round.append(
                dict(
                    round=rnd,
                    practice_successes=collection["practice_success"],
                    attempted_demos=len(collection["demos"]),
                    successful_demos=sum(r["success"] for r in collection["demos"]),
                    new_demo_rows=sum(r["accepted_states"] for r in collection["demos"]),
                    corrections=len(collection["corrections"]),
                    teacher_queries=collection["queries"],
                    pool_states=collection["total"],
                    unique_inputs=collection["unique_inputs"],
                    demo_share=collection["demo_share"],
                    candidate_gate_scores=candidates,
                    deployed=heads[-1],
                    promoted=deploy,
                )
            )
        data = {tag: read_episodes("report", tag) for tag in dict.fromkeys(heads)}
        assert len(set(initial.values())) == len(initial) == 48
        values = [[r["success"] for r in data[tag]] for tag in heads]
        assert [sum(v) for v in values] == final[slug]["scores"] and heads == final[slug]["tags"]
        for i in range(3):
            counts[i] += gate_scores[i]
            overall[i].extend(values[i])
        for j, seed in enumerate(design["splits"]["report"]):
            record = dict(task=slug, seed=seed, initial_observation_sha256=initial[seed])
            for key, tag in zip(("warm", "r1", "r2"), heads, strict=True):
                record[key + "_head"] = tag
                record[key + "_success"] = int(data[tag][j]["success"])
                record[key + "_steps"] = data[tag][j]["native_steps"]
            records.append(record)
        tasks[slug] = dict(
            gate=gate_scores,
            report=[sum(v) for v in values],
            heads=heads,
            paired=changes(values[0], values[2]),
            rounds=per_round,
            checkpoint_sha256=checkpoint_hashes,
        )
    calls = [json.loads(s) for s in (root / "server/teacher/draws.jsonl").read_text().splitlines()]
    assert len(calls) == len({c["request_id"] for c in calls}) == expected_requests
    assert all(
        c["model_revision"] == teacher["model_revision"]
        and len(c["draws"]) == len({d["seed"] for d in c["draws"]}) == 2
        for c in calls
    )
    summary = dict(
        teacher={k: teacher[k] for k in ("model_id", "model_revision", "backbone_revision")},
        student={k: encoder[k] for k in ("model_id", "revision", "parameters", "feature_dim")},
        order=["warm", "deployed_round_1", "deployed_round_2"],
        tasks=tasks,
        gate_total=counts,
        report_total=[sum(v) for v in overall],
        report_n=len(records),
        primary_paired=changes(overall[0], overall[2]),
        teacher_requests=expected_requests,
        gate_episodes=len(gate_rows),
        report_episodes=sum(20 * len(set(r["heads"])) for r in tasks.values()),
    )
    destination.mkdir(parents=True, exist_ok=True)
    for name, obj in [("results", summary), ("design", design), ("laplace", requests)]:
        (destination / (name + ".json")).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    for name, rows in [("paired-report", records), ("gate", gate_rows)]:
        with (destination / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print("Gate", counts, "Report", summary["report_total"], summary["primary_paired"])
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    export(args.root, args.destination)
