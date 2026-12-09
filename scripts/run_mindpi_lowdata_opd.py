#!/usr/bin/env python3
"""Capped-weight 8-demo OPD re-eval + 2-demo -> OPD Round 1 -> OPD Round 2 curve across 5 LIBERO tasks.

Fixes small-correction overweighting by setting:
    demo_to_correction = max(3.0, n_demo / n_corr)
which guarantees BOTH:
  1) aggregate demo mass >= 75%, AND
  2) per-state correction weight <= 1.0x per-state demo weight.

Reuses all already-collected MindPI K=2 demos (seeds 5000..5007) and 130 fresh pools
from runs/mindpi-multitask-20261208/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from native_vlm_features import NativeFrozenVLMEncoder, load_archived_observation, native_observation
from run_mindpi_multitask_opd import (
    TASKS,
    cases_for_task,
    http_json,
    rollout_student_cases,
    save_json,
)
from ssr_opd.native_chunk import (
    fit_feature_calibration,
    save_native_checkpoint,
    train_native_head,
)


def capped_demo_ratio(n_demo: int, n_corr: int) -> float:
    """Guarantee >=75% aggregate demo mass AND per-state corr weight <= per-state demo weight."""
    return float(max(3.0, n_demo / max(1, n_corr)))


def cmd_fix8_opd(args):
    """Re-train & re-eval 8-demo OPD-MSE and OPD-NLL with capped per-state correction weight."""
    run_dir = Path(args.run_dir)
    pools_dir = run_dir / "pools"
    stage_dir = run_dir / "student_stage"
    stage_report = json.loads((stage_dir / "stage_report.json").read_text())
    opd_labels = json.loads((stage_dir / "opd_labels.json").read_text())

    out_dir = run_dir / "opd_capped_8demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading frozen SmolVLM2-500M encoder on CUDA for capped 8-demo OPD...", flush=True)
    encoder = NativeFrozenVLMEncoder(args.student_snapshot, model="500m", device="cuda")

    report = {"tasks": {}, "aggregate": {}}
    for task in TASKS:
        slug = task["slug"]
        t_rep = dict(stage_report["tasks"][slug])
        task_in = stage_dir / slug
        task_out = out_dir / slug
        task_out.mkdir(parents=True, exist_ok=True)

        ds = torch.load(task_in / "demo_dataset.pt", map_location="cpu", weights_only=False)
        X_demo, Y_demo = ds["X_demo"], ds["Y_demo"]
        calibration = ds["calibration"]
        action_stats = ds["action_stats"]
        eval_cases = cases_for_task(pools_dir, task, "eval", record_video=False)

        for branch in ("mse", "nll"):
            feat_map = torch.load(task_in / f"practice_features_{branch}.pt", map_location="cpu", weights_only=True)
            corr_x, corr_y = [], []
            for cid, feat in feat_map.items():
                if cid in opd_labels:
                    lab = opd_labels[cid]
                    corr_x.append(feat)
                    corr_y.append(torch.tensor([lab["draw0"], lab["draw1"]], dtype=torch.float32))

            if len(corr_x) == 0:
                t_rep[f"eval_opd_capped_{branch}"] = t_rep[f"eval_demos_{branch}"]
                t_rep[f"opd_ratio_{branch}"] = None
                continue

            ratio = capped_demo_ratio(len(X_demo), len(corr_x))
            X_all = torch.cat([X_demo, torch.stack(corr_x)], dim=0)
            Y_all = torch.cat([Y_demo, torch.stack(corr_y)], dim=0)
            origins = ["demo"] * len(X_demo) + ["correction"] * len(corr_x)

            head, meta = train_native_head(
                X_all, Y_all, origins=origins, action_stats=action_stats,
                calibration=calibration, encoder_manifest=encoder.manifest,
                objective=branch, updates=args.updates, seed=7, batch_size=16,
                demo_to_correction=ratio,
            )
            save_native_checkpoint(
                task_out / f"opd_capped_{branch}.pt", head,
                encoder_manifest=encoder.manifest, training_metadata=meta,
            )
            eval_res, _ = rollout_student_cases(
                encoder=encoder, head=head, cases=eval_cases,
                out_dir=task_out / f"eval_{branch}",
                native_python=args.native_python, pear_root=args.pear_root,
            )
            s_cnt = sum(r["success"] for r in eval_res)
            t_rep[f"eval_opd_capped_{branch}"] = s_cnt
            t_rep[f"opd_ratio_{branch}"] = round(ratio, 2)
            print(
                f"  [8-demo capped] {slug} OPD-{branch.upper()} (+{len(corr_x)} corr, ratio={ratio:.1f}): "
                f"{t_rep[f'eval_demos_{branch}']}/10 -> {s_cnt}/10",
                flush=True,
            )

        report["tasks"][slug] = t_rep
        save_json(out_dir / "report_8demo_capped.json", report)

    active = list(report["tasks"].values())
    report["aggregate"] = {
        "eval_demos_mse": sum(v["eval_demos_mse"] for v in active),
        "eval_opd_capped_mse": sum(v["eval_opd_capped_mse"] for v in active),
        "eval_demos_nll": sum(v["eval_demos_nll"] for v in active),
        "eval_opd_capped_nll": sum(v["eval_opd_capped_nll"] for v in active),
        "eval_total": sum(v["eval_total"] for v in active),
    }
    save_json(out_dir / "report_8demo_capped.json", report)
    print("\n=== 8-DEMO CAPPED-WEIGHT OPD SUMMARY ===")
    print(json.dumps(report["aggregate"], indent=2), flush=True)


def cmd_lowdata_round(args):
    """Run 2-demo warmstart + iterative OPD rounds (R0=demos, R1=OPD1, R2=OPD2).

    Because MindPI (~12.2 GB) + SmolVLM2-500M (~1.1 GB) BOTH fit comfortably inside
    the RTX 4090's 24 GB VRAM simultaneously (~13.5 GB total!), this command can
    run R0 -> MindPI label -> R1 -> MindPI label -> R2 in one seamless pass!
    """
    run_dir = Path(args.run_dir)
    pools_dir = run_dir / "pools"
    demos_dir = run_dir / "demos"
    out_dir = run_dir / f"lowdata_{args.num_demos}demo_opd"
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_meta = json.loads((demos_dir / "teacher.json").read_text())
    action_stats = teacher_meta["statistics"]
    demo_summary = json.loads((demos_dir / "summary.json").read_text())

    url = args.model_url.rstrip("/")
    http_json(url + "/health", 30)

    print(f"Loading frozen SmolVLM2-500M encoder on CUDA (alongside MindPI server)...", flush=True)
    encoder = NativeFrozenVLMEncoder(args.student_snapshot, model="500m", device="cuda")

    report = {"num_demos": args.num_demos, "rounds": args.rounds, "tasks": {}, "aggregate": {}}
    req_counter = 0

    for task in TASKS:
        slug = task["slug"]
        task_out = out_dir / slug
        task_out.mkdir(parents=True, exist_ok=True)

        # Take the first `num_demos` clean MindPI demos (seeds 5000..5000+num_demos-1)
        succ_eps = [e for e in demo_summary["tasks"][slug]["episodes"] if e["success"]][: args.num_demos]
        feats, targets = [], []
        for ep in succ_eps:
            ep_dir = demos_dir / slug / f"seed-{ep['case']['scene_seed']}"
            for q in range(int(ep["teacher_queries"])):
                qdir = ep_dir / f"query-{q:03d}"
                obs_rec = load_archived_observation(qdir / "observation.json")
                draws = json.loads((qdir / "teacher-draws.json").read_text())["draws"]
                f = torch.as_tensor(encoder.encode(native_observation(obs_rec)), dtype=torch.float32).cpu()
                y = torch.tensor([draws[0]["native_actions"], draws[1]["native_actions"]], dtype=torch.float32)
                feats.append(f)
                targets.append(y)

        X_demo = torch.stack(feats)
        Y_demo = torch.stack(targets)
        calibration = fit_feature_calibration(X_demo)

        eval_cases = cases_for_task(pools_dir, task, "eval", record_video=False)
        prac_cases = cases_for_task(pools_dir, task, "practice", record_video=False)

        task_rec = {
            "suite": task["suite"],
            "task_id": task["task_id"],
            "demo_episodes": len(succ_eps),
            "demo_states": len(X_demo),
            "branches": {},
        }
        print(f"\n=== LOW-DATA ({args.num_demos} demos, {len(X_demo)} states): {slug} ===", flush=True)

        for branch in ("mse", "nll"):
            corr_x_all, corr_y_all = [], []
            branch_rounds = []

            for r in range(args.rounds + 1):
                if r == 0:
                    X_tr, Y_tr = X_demo, Y_demo
                    origins = ["demo"] * len(X_demo)
                    ratio = 3.0
                else:
                    if len(corr_x_all) == 0:
                        # No new failures to correct; carry forward previous eval score
                        prev = dict(branch_rounds[-1])
                        prev["round"] = r
                        prev["note"] = "no_practice_failures"
                        branch_rounds.append(prev)
                        continue
                    X_tr = torch.cat([X_demo, torch.stack(corr_x_all)], dim=0)
                    Y_tr = torch.cat([Y_demo, torch.stack(corr_y_all)], dim=0)
                    origins = ["demo"] * len(X_demo) + ["correction"] * len(corr_x_all)
                    ratio = 3.0  # standard 75% demo anchor / 25% OPD correction mass

                head, meta = train_native_head(
                    X_tr, Y_tr, origins=origins, action_stats=action_stats,
                    calibration=calibration, encoder_manifest=encoder.manifest,
                    objective=branch, updates=args.updates, seed=7, batch_size=16,
                    demo_to_correction=ratio,
                )
                save_native_checkpoint(
                    task_out / f"{branch}_r{r}.pt", head,
                    encoder_manifest=encoder.manifest, training_metadata=meta,
                )

                # Evaluate on 10 untouched EVAL starts (6000..6009)
                eval_res, _ = rollout_student_cases(
                    encoder=encoder, head=head, cases=eval_cases,
                    out_dir=task_out / f"eval_{branch}_r{r}",
                    native_python=args.native_python, pear_root=args.pear_root,
                )
                eval_s = sum(x["success"] for x in eval_res)

                r_entry = {
                    "round": r,
                    "demo_states": len(X_demo),
                    "corr_states": len(corr_x_all),
                    "ratio": round(ratio, 2),
                    "eval_successes": eval_s,
                    "eval_total": len(eval_cases),
                }

                # If another OPD round follows, run PRACTICE on 8 starts (7000..7007) & query MindPI K=2
                if r < args.rounds:
                    prac_res, cands = rollout_student_cases(
                        encoder=encoder, head=head, cases=prac_cases,
                        out_dir=task_out / f"practice_{branch}_r{r}",
                        native_python=args.native_python, pear_root=args.pear_root,
                        archive_for_opd=True,
                    )
                    prac_s = sum(x["success"] for x in prac_res)
                    r_entry["practice_successes"] = prac_s
                    r_entry["new_opd_states"] = len(cands)

                    for c in cands:
                        req_counter += 1
                        obs = load_archived_observation(c["observation_path"])
                        seed = 950000 + req_counter * 2
                        req = {
                            "request_id": f"ld{args.num_demos}-{slug}-{branch}-r{r}-{req_counter}",
                            "instruction": obs["instruction"],
                            "images": obs["images"],
                            "draw_seeds": [seed, seed + 1],
                        }
                        reply = http_json(url + "/act", 180, req)
                        corr_x_all.append(c["feature"])
                        corr_y_all.append(
                            torch.tensor(
                                [reply["draws"][0]["native_actions"], reply["draws"][1]["native_actions"]],
                                dtype=torch.float32,
                            )
                        )

                branch_rounds.append(r_entry)
                print(
                    f"  [{args.num_demos}-demo] {slug} {branch.upper()} R{r} "
                    f"(demo={len(X_demo)}, corr={r_entry['corr_states']}): "
                    f"EVAL={eval_s}/10"
                    + (f" | PRAC={r_entry['practice_successes']}/8 (+{r_entry['new_opd_states']} OPD)" if "practice_successes" in r_entry else ""),
                    flush=True,
                )

            task_rec["branches"][branch] = branch_rounds

        report["tasks"][slug] = task_rec
        save_json(out_dir / "lowdata_report.json", report)

    # Aggregate across all 5 tasks per round & branch
    agg = {}
    for branch in ("mse", "nll"):
        agg[branch] = []
        for r in range(args.rounds + 1):
            agg[branch].append({
                "round": r,
                "eval_successes": sum(report["tasks"][t["slug"]]["branches"][branch][r]["eval_successes"] for t in TASKS),
                "eval_total": 50,
                "total_corr_states": sum(report["tasks"][t["slug"]]["branches"][branch][r]["corr_states"] for t in TASKS),
            })
    report["aggregate"] = agg
    save_json(out_dir / "lowdata_report.json", report)
    print(f"\n=== LOW-DATA ({args.num_demos}-DEMO) OPD CURVE SUMMARY ===")
    print(json.dumps(agg, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c1 = sub.add_parser("fix8-opd")
    c1.add_argument("--run-dir", required=True)
    c1.add_argument("--student-snapshot", required=True)
    c1.add_argument("--native-python", required=True)
    c1.add_argument("--pear-root", required=True)
    c1.add_argument("--updates", type=int, default=2000)

    c2 = sub.add_parser("lowdata-opd")
    c2.add_argument("--run-dir", required=True)
    c2.add_argument("--model-url", default="http://127.0.0.1:8012")
    c2.add_argument("--student-snapshot", required=True)
    c2.add_argument("--native-python", required=True)
    c2.add_argument("--pear-root", required=True)
    c2.add_argument("--num-demos", type=int, default=2)
    c2.add_argument("--rounds", type=int, default=2)
    c2.add_argument("--updates", type=int, default=2000)

    args = p.parse_args()
    if args.cmd == "fix8-opd":
        cmd_fix8_opd(args)
    elif args.cmd == "lowdata-opd":
        cmd_lowdata_round(args)


if __name__ == "__main__":
    main()
