#!/usr/bin/env python3
"""Multi-task MindPI (Qwen3-VL-4B VLA) teacher + SmolVLM2-500M native student OPD pipeline.

Supports all LIBERO suites (libero_object, libero_spatial, libero_goal) with
suite-native horizons, disjoint fresh random-init pools:
  - TRAIN demos:    seeds 5000..5007 (8 starts / task)
  - PRACTICE (OPD): seeds 7000..7007 (8 starts / task)
  - EVAL (heldout): seeds 6000..6009 (10 starts / task)

Subcommands:
  sim-worker       Isolated LIBERO simulator worker (runs in libero python)
  collect-demos    Run MindPI K=2 teacher on all 5 tasks x 8 TRAIN starts
  student-stage    Encode demos, fit Untrained/Demos-MSE/Demos-NLL, eval on 10 EVAL starts,
                   and run own-policy PRACTICE rollouts on 8 PRACTICE starts
  label-opd        Query MindPI K=2 on student-visited failing PRACTICE states
  opd-retrain-eval Refit OPD-MSE & OPD-NLL (75% demo anchor) and eval on 10 EVAL starts
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

ACTION_SPACE = "native_LIBERO_relative_OSC_POSE"
CHUNK = 16

TASKS = [
    {"suite": "libero_object", "task_id": 1, "slug": "object1_cream_cheese", "horizon": 280},
    {"suite": "libero_object", "task_id": 0, "slug": "object0_soup", "horizon": 280},
    {"suite": "libero_object", "task_id": 2, "slug": "object2_salad_dressing", "horizon": 280},
    {"suite": "libero_spatial", "task_id": 0, "slug": "spatial0_bowl_between", "horizon": 220},
    {"suite": "libero_goal", "task_id": 0, "slug": "goal0_open_middle_drawer", "horizon": 300},
]


def save_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def http_json(url: str, timeout: float, body=None):
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read(8192).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    if "error" in out:
        raise RuntimeError(out)
    return out


def load_pool_meta(pool_npy: Path):
    meta = json.loads(pool_npy.with_suffix(".json").read_text())
    return meta


def cases_for_task(pools_dir: Path, task: dict, split: str, *, record_video: bool = False):
    pool_npy = pools_dir / f"{task['slug']}_{split}.npy"
    meta = load_pool_meta(pool_npy)
    cases = []
    for i, seed in enumerate(meta["seeds"]):
        cases.append({
            "suite": task["suite"],
            "task_id": task["task_id"],
            "slug": task["slug"],
            "horizon": task["horizon"],
            "split": split,
            "trial_id": 1000 + i,
            "scene_seed": int(seed),
            "fresh_starts": str(pool_npy),
            "record_video": record_video,
        })
    return cases


# ---------------------------------------------------------------------------
# Multi-suite LIBERO simulator worker (runs in libero python)
# ---------------------------------------------------------------------------
class MultiSuiteSimulation:
    def __init__(self, case: dict, output: str):
        import imageio.v2 as imageio
        from ssr_opd.robot_sim import environment_class, use_fresh_starts

        pool_path = Path(case["fresh_starts"])
        self.pool = load_pool_meta(pool_path)
        use_fresh_starts(str(pool_path))
        self.suite = case["suite"]
        self.horizon = int(case["horizon"])
        self.env = environment_class()(self.suite, int(case["task_id"]), int(case["trial_id"]))
        self.env.FRAME_SIZE = 256
        self.writer = None
        self.steps = 0
        self.success = False
        self.done = False
        self.case = case
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        try:
            self.observation = self.env._open_scene()
            self.instruction = str(self.env._benchmark().get_task(int(case["task_id"])).language)
            if case.get("record_video", False):
                self.writer = imageio.get_writer(
                    str(self.output / "rollout.mp4"), fps=20, codec="libx264", quality=7
                )
                self.frame()
        except BaseException:
            self.close()
            raise

    def frame(self):
        if self.writer is None:
            return
        self.writer.append_data(
            np.concatenate(
                [self.observation[k][::-1, ::-1] for k in ("agentview_image", "robot0_eye_in_hand_image")],
                axis=1,
            )
        )

    def result(self, trace=None):
        from smolvla_native_worker import encode_png, raw_images, raw_state

        images = [base64.b64encode(encode_png(x)).decode() for x in raw_images(self.observation)]
        return {
            "images": images,
            "raw_state": raw_state(self.observation),
            "instruction": self.instruction,
            "native_steps": self.steps,
            "native_step_limit": self.horizon,
            "success": self.success,
            "done": self.done,
            "action_space": ACTION_SPACE,
            "executed": trace or [],
            "pool_sha256": self.pool["sha256"],
            "reset_stabilization_steps": 10,
        }

    def step(self, actions):
        from smolvla_native_worker import raw_state

        values = np.asarray(actions, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 7 or not 1 <= len(values) <= CHUNK:
            raise ValueError(f"Expected [1..16, 7] actions, got {values.shape}")
        if self.done:
            raise RuntimeError("Cannot step a terminated episode")
        trace = []
        for action in values:
            if self.steps >= self.horizon:
                break
            before = raw_state(self.observation)
            self.observation, reward, scene_done, _ = self.env.scene.step(action.tolist())
            self.steps += 1
            self.success = bool(self.env.scene.check_success())
            self.done = bool(self.success or scene_done or self.steps >= self.horizon)
            self.frame()
            trace.append({
                "native_step": self.steps,
                "action": action.tolist(),
                "before_state": before,
                "after_state": raw_state(self.observation),
                "success": self.success,
                "scene_done": bool(scene_done),
                "reward": float(reward),
            })
            if self.done:
                break
        return self.result(trace)

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        finally:
            self.env._close_scene()


def sim_worker():
    wire, env = sys.stdout, None
    try:
        for line in sys.stdin:
            try:
                req = json.loads(line)
                with redirect_stdout(sys.stderr):
                    cmd = req["command"]
                    if cmd == "reset":
                        if env is not None:
                            env.close()
                        env = MultiSuiteSimulation(req["case"], req["output"])
                        reply = env.result()
                    elif cmd == "step" and env is not None:
                        reply = env.step(req["actions"])
                    elif cmd == "close":
                        if env is not None:
                            env.close()
                            env = None
                        reply = {"closed": True}
                    else:
                        raise ValueError(f"Unknown command: {cmd}")
                wire.write(json.dumps(reply, allow_nan=False) + "\n")
                wire.flush()
                if cmd == "close":
                    break
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                wire.write(json.dumps({"error": type(exc).__name__, "message": str(exc)}) + "\n")
                wire.flush()
    finally:
        if env is not None:
            env.close()


class SimClient:
    def __init__(self, native_python: str, pear_root: str, log_path: Path):
        from smolvla_libero_baseline import simulator_environment

        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("wb")
        env = simulator_environment({
            "native_python": native_python,
            "pear_root": pear_root,
            "repository_root": str(ROOT),
        })
        Path(env["XDG_RUNTIME_DIR"]).mkdir(mode=0o700, parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [native_python, str(Path(__file__).resolve()), "sim-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
        )

    def call(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((json.dumps(payload, allow_nan=False) + "\n").encode())
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Simulator worker exited unexpectedly")
        out = json.loads(line.decode())
        if "error" in out:
            raise RuntimeError(f"Sim error: {out}")
        return out

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    self.call({"command": "close"})
                except Exception:
                    pass
                self.proc.terminate()
                self.proc.wait(timeout=10)
        finally:
            self.log.close()


# ---------------------------------------------------------------------------
# Stage 1: Collect MindPI K=2 teacher demos across 5 tasks x 8 TRAIN starts
# ---------------------------------------------------------------------------
def cmd_collect_demos(args):
    from smolvla_libero_baseline import archive_observation

    run_dir = Path(args.run_dir)
    pools_dir = run_dir / "pools"
    demos_dir = run_dir / "demos"
    demos_dir.mkdir(parents=True, exist_ok=True)

    url = args.model_url.rstrip("/")
    health = http_json(url + "/health", 30)
    save_json(demos_dir / "teacher.json", health)

    summary = {"teacher": health["model_id"], "tasks": {}}
    total_ep = sum(len(cases_for_task(pools_dir, t, "train")) for t in TASKS)
    ep_counter = 0

    for task in TASKS:
        slug = task["slug"]
        task_dir = demos_dir / slug
        task_dir.mkdir(parents=True, exist_ok=True)
        cases = cases_for_task(pools_dir, task, "train", record_video=True)
        task_results = []

        client = SimClient(args.native_python, args.pear_root, task_dir / "sim.log")
        try:
            for case in cases:
                ep_counter += 1
                ep_dir = task_dir / f"seed-{case['scene_seed']}"
                res_path = ep_dir / "result.json"
                if res_path.exists():
                    prev = json.loads(res_path.read_text())
                    if prev.get("status") in {"success", "native_horizon", "scene_done"}:
                        task_results.append(prev)
                        print(
                            f"[{ep_counter}/{total_ep}] SKIP {slug} seed={case['scene_seed']} "
                            f"success={prev['success']} steps={prev['native_steps']}",
                            flush=True,
                        )
                        continue
                ep_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                obs = client.call({"command": "reset", "case": case, "output": str(ep_dir)})
                query = 0
                pair_l2s = []
                teacher_secs = []
                while not obs["done"]:
                    qdir = ep_dir / f"query-{query:03d}"
                    archive_observation(qdir, obs)
                    req_id = f"demo-{slug}-s{case['scene_seed']}-q{query}"
                    seed = 740000 + ep_counter * 1000 + query * 2
                    req = {
                        "request_id": req_id,
                        "instruction": obs["instruction"],
                        "images": obs["images"],
                        "draw_seeds": [seed, seed + 1],
                    }
                    tq = time.monotonic()
                    reply = http_json(url + "/act", 180, req)
                    teacher_secs.append(time.monotonic() - tq)
                    pair_l2s.append(float(reply["mean_native_pair_l2"]))
                    save_json(qdir / "teacher-draws.json", reply)
                    rem = int(task["horizon"]) - int(obs["native_steps"])
                    actions = reply["draws"][0]["native_actions"][:rem]
                    obs = client.call({"command": "step", "actions": actions})
                    query += 1
                status = (
                    "success"
                    if obs["success"]
                    else "native_horizon"
                    if obs["native_steps"] == task["horizon"]
                    else "scene_done"
                )
                ep_res = {
                    "case": case,
                    "success": bool(obs["success"]),
                    "status": status,
                    "native_steps": int(obs["native_steps"]),
                    "teacher_queries": query,
                    "mean_pair_l2": float(np.mean(pair_l2s)) if pair_l2s else 0.0,
                    "median_query_sec": float(np.median(teacher_secs)) if teacher_secs else 0.0,
                    "wall_sec": round(time.monotonic() - t0, 2),
                }
                save_json(res_path, ep_res)
                task_results.append(ep_res)
                tag = "SUCCESS" if ep_res["success"] else "FAIL"
                print(
                    f"[{ep_counter}/{total_ep}] {slug} seed={case['scene_seed']} {tag} "
                    f"steps={ep_res['native_steps']}/{task['horizon']} q={query} "
                    f"pair_l2={ep_res['mean_pair_l2']:.3f} ({ep_res['wall_sec']:.1f}s)",
                    flush=True,
                )
        finally:
            client.close()

        succ = sum(r["success"] for r in task_results)
        summary["tasks"][slug] = {
            "suite": task["suite"],
            "task_id": task["task_id"],
            "horizon": task["horizon"],
            "successes": succ,
            "total": len(task_results),
            "episodes": task_results,
        }
        save_json(demos_dir / "summary.json", summary)
        print(f"==> TASK {slug}: MindPI Teacher {succ}/{len(task_results)}", flush=True)

    tot_s = sum(v["successes"] for v in summary["tasks"].values())
    tot_n = sum(v["total"] for v in summary["tasks"].values())
    print(f"=== ALL DEMOS COMPLETE: MindPI Teacher {tot_s}/{tot_n} ===", flush=True)


# ---------------------------------------------------------------------------
# Helper: roll out a NativeChunkHead on a list of cases
# ---------------------------------------------------------------------------
def rollout_student_cases(
    *,
    encoder,
    head,
    cases: list[dict],
    out_dir: Path,
    native_python: str,
    pear_root: str,
    archive_for_opd: bool = False,
):
    import torch
    from native_vlm_features import native_observation
    from smolvla_libero_baseline import archive_observation

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    opd_candidates = []  # for failing episodes when archive_for_opd=True

    client = SimClient(native_python, pear_root, out_dir / "sim.log")
    try:
        for case in cases:
            ep_dir = out_dir / f"seed-{case['scene_seed']}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            obs = client.call({"command": "reset", "case": case, "output": str(ep_dir)})
            query = 0
            latencies_ms = []
            ep_obs_records = []
            ep_features = []

            while not obs["done"]:
                torch.cuda.synchronize()
                ts = time.perf_counter()
                enc_obs = native_observation(obs)
                feat = torch.as_tensor(encoder.encode(enc_obs), dtype=torch.float32).cpu()
                torch.cuda.synchronize()
                actions = head.deterministic_actions(feat[None])[0].detach().cpu()
                latencies_ms.append(1000.0 * (time.perf_counter() - ts))

                if archive_for_opd:
                    ep_obs_records.append((query, obs))
                    ep_features.append(feat)

                rem = int(case["horizon"]) - int(obs["native_steps"])
                req_actions = actions[: min(CHUNK, rem)].tolist()
                obs = client.call({"command": "step", "actions": req_actions})
                query += 1

            status = (
                "success"
                if obs["success"]
                else "native_horizon"
                if obs["native_steps"] == case["horizon"]
                else "scene_done"
            )
            ep_res = {
                "case": case,
                "success": bool(obs["success"]),
                "status": status,
                "native_steps": int(obs["native_steps"]),
                "student_queries": query,
                "latency_p50_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
                "wall_sec": round(time.monotonic() - t0, 2),
            }
            save_json(ep_dir / "result.json", ep_res)
            results.append(ep_res)

            # For OPD: on failing practice episodes, pick up to 3 evenly spaced student-visited states
            if archive_for_opd and not ep_res["success"] and len(ep_obs_records) > 0:
                n = len(ep_obs_records)
                picks = sorted(set([max(0, n // 4), n // 2, min(n - 1, (3 * n) // 4)]))
                for idx in picks:
                    q_idx, q_obs = ep_obs_records[idx]
                    qdir = ep_dir / f"opd-state-q{q_idx:03d}"
                    archive_observation(qdir, q_obs)
                    opd_candidates.append({
                        "slug": case["slug"],
                        "scene_seed": case["scene_seed"],
                        "query_index": q_idx,
                        "native_steps": int(q_obs["native_steps"]),
                        "observation_path": str((qdir / "observation.json").resolve()),
                        "feature": ep_features[idx],
                    })
    finally:
        client.close()

    return results, opd_candidates


# ---------------------------------------------------------------------------
# Stage 2: Encode demos, fit Untrained/Demos-MSE/Demos-NLL, Eval + Practice
# ---------------------------------------------------------------------------
def cmd_student_stage(args):
    import torch
    from native_vlm_features import NativeFrozenVLMEncoder, load_archived_observation, native_observation
    from ssr_opd.native_chunk import (
        NativeChunkHead,
        fit_feature_calibration,
        save_native_checkpoint,
        train_native_head,
    )

    run_dir = Path(args.run_dir)
    pools_dir = run_dir / "pools"
    demos_dir = run_dir / "demos"
    stage_dir = run_dir / "student_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    teacher_meta = json.loads((demos_dir / "teacher.json").read_text())
    action_stats = teacher_meta["statistics"]
    demo_summary = json.loads((demos_dir / "summary.json").read_text())

    print("Loading frozen SmolVLM2-500M encoder on CUDA...", flush=True)
    encoder = NativeFrozenVLMEncoder(args.student_snapshot, model="500m", device="cuda")

    stage_report = {"tasks": {}}
    all_practice_failures = []  # metadata for MindPI labeling

    for task in TASKS:
        slug = task["slug"]
        t_info = demo_summary["tasks"][slug]
        succ_eps = [e for e in t_info["episodes"] if e["success"]]
        print(f"\n=== STUDENT STAGE: {slug} (clean MindPI demos: {len(succ_eps)}/{t_info['total']}) ===", flush=True)

        task_out = stage_dir / slug
        task_out.mkdir(parents=True, exist_ok=True)

        if len(succ_eps) == 0:
            stage_report["tasks"][slug] = {
                "teacher_demos": f"0/{t_info['total']}",
                "skipped": True,
                "reason": "0 successful teacher demos",
            }
            save_json(stage_dir / "stage_report.json", stage_report)
            continue

        # 1. Encode all clean demo states
        feats, targets = [], []
        for ep in succ_eps:
            ep_dir = demos_dir / slug / f"seed-{ep['case']['scene_seed']}"
            for q in range(int(ep["teacher_queries"])):
                qdir = ep_dir / f"query-{q:03d}"
                obs_rec = load_archived_observation(qdir / "observation.json")
                draws = json.loads((qdir / "teacher-draws.json").read_text())["draws"]
                enc_obs = native_observation(obs_rec)
                f = torch.as_tensor(encoder.encode(enc_obs), dtype=torch.float32).cpu()
                y = torch.tensor(
                    [draws[0]["native_actions"], draws[1]["native_actions"]], dtype=torch.float32
                )
                feats.append(f)
                targets.append(y)

        X_demo = torch.stack(feats)
        Y_demo = torch.stack(targets)
        calibration = fit_feature_calibration(X_demo)
        torch.save(
            {
                "X_demo": X_demo,
                "Y_demo": Y_demo,
                "calibration": calibration,
                "encoder_manifest": encoder.manifest,
                "action_stats": action_stats,
            },
            task_out / "demo_dataset.pt",
        )
        print(f"  Encoded {len(X_demo)} demo states from {len(succ_eps)} episodes.", flush=True)

        # 2. Build Untrained (0 updates), Demos-MSE (2000 updates), Demos-NLL (2000 updates)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            untrained_head = NativeChunkHead(X_demo.shape[1], "nll", action_stats, calibration).eval()

        origins = ["demo"] * len(X_demo)
        t_fit = time.monotonic()
        mse_head, mse_meta = train_native_head(
            X_demo, Y_demo, origins=origins, action_stats=action_stats,
            calibration=calibration, encoder_manifest=encoder.manifest,
            objective="mse", updates=args.updates, seed=7, batch_size=16,
        )
        nll_head, nll_meta = train_native_head(
            X_demo, Y_demo, origins=origins, action_stats=action_stats,
            calibration=calibration, encoder_manifest=encoder.manifest,
            objective="nll", updates=args.updates, seed=7, batch_size=16,
        )
        save_native_checkpoint(
            task_out / "demos_mse.pt", mse_head,
            encoder_manifest=encoder.manifest, training_metadata=mse_meta,
        )
        save_native_checkpoint(
            task_out / "demos_nll.pt", nll_head,
            encoder_manifest=encoder.manifest, training_metadata=nll_meta,
        )
        print(
            f"  Trained Demos-MSE (loss {mse_meta['loss_history'][0]:.3f}->{mse_meta['loss_history'][-1]:.3f}) "
            f"& Demos-NLL (loss {nll_meta['loss_history'][0]:.3f}->{nll_meta['loss_history'][-1]:.3f}) "
            f"in {time.monotonic()-t_fit:.1f}s",
            flush=True,
        )

        # 3. Evaluate Untrained, Demos-MSE, Demos-NLL on 10 untouched EVAL starts (6000..6009)
        eval_cases = cases_for_task(pools_dir, task, "eval", record_video=True)
        eval_untrained, _ = rollout_student_cases(
            encoder=encoder, head=untrained_head, cases=eval_cases,
            out_dir=task_out / "eval_untrained",
            native_python=args.native_python, pear_root=args.pear_root,
        )
        eval_mse, _ = rollout_student_cases(
            encoder=encoder, head=mse_head, cases=eval_cases,
            out_dir=task_out / "eval_demos_mse",
            native_python=args.native_python, pear_root=args.pear_root,
        )
        eval_nll, _ = rollout_student_cases(
            encoder=encoder, head=nll_head, cases=eval_cases,
            out_dir=task_out / "eval_demos_nll",
            native_python=args.native_python, pear_root=args.pear_root,
        )

        u_s = sum(r["success"] for r in eval_untrained)
        m_s = sum(r["success"] for r in eval_mse)
        n_s = sum(r["success"] for r in eval_nll)
        lat_ms = float(np.median([r["latency_p50_ms"] for r in eval_nll if r["latency_p50_ms"] > 0]))
        print(
            f"  EVAL {slug} (10 untouched starts): Untrained={u_s}/10 | Demos-MSE={m_s}/10 | Demos-NLL={n_s}/10 "
            f"(p50={lat_ms:.1f}ms)",
            flush=True,
        )

        # 4. Own-policy PRACTICE rollouts on 8 fresh PRACTICE starts (7000..7007)
        prac_cases = cases_for_task(pools_dir, task, "practice", record_video=False)
        prac_mse, cand_mse = rollout_student_cases(
            encoder=encoder, head=mse_head, cases=prac_cases,
            out_dir=task_out / "practice_mse",
            native_python=args.native_python, pear_root=args.pear_root,
            archive_for_opd=True,
        )
        prac_nll, cand_nll = rollout_student_cases(
            encoder=encoder, head=nll_head, cases=prac_cases,
            out_dir=task_out / "practice_nll",
            native_python=args.native_python, pear_root=args.pear_root,
            archive_for_opd=True,
        )

        # Save cached features & queue metadata for MindPI labeling
        for branch, cands in (("mse", cand_mse), ("nll", cand_nll)):
            feat_map = {}
            for idx, c in enumerate(cands):
                cid = f"{slug}-{branch}-s{c['scene_seed']}-q{c['query_index']}"
                feat_map[cid] = c["feature"]
                all_practice_failures.append({
                    "id": cid,
                    "slug": slug,
                    "branch": branch,
                    "scene_seed": c["scene_seed"],
                    "query_index": c["query_index"],
                    "native_steps": c["native_steps"],
                    "observation_path": c["observation_path"],
                })
            torch.save(feat_map, task_out / f"practice_features_{branch}.pt")

        pm_s = sum(r["success"] for r in prac_mse)
        pn_s = sum(r["success"] for r in prac_nll)
        print(
            f"  PRACTICE {slug} (8 starts): Demos-MSE={pm_s}/8 ({len(cand_mse)} OPD states) | "
            f"Demos-NLL={pn_s}/8 ({len(cand_nll)} OPD states)",
            flush=True,
        )

        stage_report["tasks"][slug] = {
            "suite": task["suite"],
            "task_id": task["task_id"],
            "teacher_successes": len(succ_eps),
            "teacher_total": t_info["total"],
            "demo_states": len(X_demo),
            "eval_untrained": u_s,
            "eval_demos_mse": m_s,
            "eval_demos_nll": n_s,
            "eval_total": len(eval_cases),
            "practice_demos_mse": pm_s,
            "practice_demos_nll": pn_s,
            "practice_total": len(prac_cases),
            "opd_states_mse": len(cand_mse),
            "opd_states_nll": len(cand_nll),
            "student_latency_p50_ms": round(lat_ms, 2),
        }
        save_json(stage_dir / "stage_report.json", stage_report)

    save_json(stage_dir / "practice_failures.json", all_practice_failures)
    print(f"\n=== STUDENT STAGE COMPLETE: {len(all_practice_failures)} student-visited states queued for MindPI OPD labeling ===", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Label student-visited failing PRACTICE states with MindPI K=2
# ---------------------------------------------------------------------------
def cmd_label_opd(args):
    from native_vlm_features import load_archived_observation

    run_dir = Path(args.run_dir)
    stage_dir = run_dir / "student_stage"
    queue = json.loads((stage_dir / "practice_failures.json").read_text())
    out_path = stage_dir / "opd_labels.json"
    labels = json.loads(out_path.read_text()) if out_path.exists() else {}

    url = args.model_url.rstrip("/")
    http_json(url + "/health", 30)

    t0 = time.monotonic()
    for i, item in enumerate(queue, 1):
        cid = item["id"]
        if cid in labels:
            continue
        obs = load_archived_observation(item["observation_path"])
        seed = 890000 + i * 2
        req = {
            "request_id": f"opd-{cid}",
            "instruction": obs["instruction"],
            "images": obs["images"],
            "draw_seeds": [seed, seed + 1],
        }
        reply = http_json(url + "/act", 180, req)
        labels[cid] = {
            "id": cid,
            "slug": item["slug"],
            "branch": item["branch"],
            "draw0": reply["draws"][0]["native_actions"],
            "draw1": reply["draws"][1]["native_actions"],
            "mean_pair_l2": float(reply["mean_native_pair_l2"]),
        }
        if i % 10 == 0 or i == len(queue):
            save_json(out_path, labels)
            print(
                f"  MindPI OPD labeled [{i}/{len(queue)}] ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
    save_json(out_path, labels)
    print(f"=== OPD LABELING COMPLETE: {len(labels)} states labeled in {time.monotonic()-t0:.1f}s ===", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Retrain OPD-MSE & OPD-NLL (75% demo anchor) & Eval on 10 EVAL starts
# ---------------------------------------------------------------------------
def cmd_opd_retrain_eval(args):
    import torch
    from native_vlm_features import NativeFrozenVLMEncoder
    from ssr_opd.native_chunk import (
        load_native_checkpoint,
        save_native_checkpoint,
        train_native_head,
    )

    run_dir = Path(args.run_dir)
    pools_dir = run_dir / "pools"
    stage_dir = run_dir / "student_stage"
    stage_report = json.loads((stage_dir / "stage_report.json").read_text())
    opd_labels = json.loads((stage_dir / "opd_labels.json").read_text())

    print("Loading frozen SmolVLM2-500M encoder on CUDA for OPD eval...", flush=True)
    encoder = NativeFrozenVLMEncoder(args.student_snapshot, model="500m", device="cuda")

    final_report = {"tasks": {}, "aggregate": {}}

    for task in TASKS:
        slug = task["slug"]
        t_rep = dict(stage_report["tasks"][slug])
        if t_rep.get("skipped"):
            final_report["tasks"][slug] = t_rep
            continue

        task_out = stage_dir / slug
        ds = torch.load(task_out / "demo_dataset.pt", map_location="cpu", weights_only=False)
        X_demo, Y_demo = ds["X_demo"], ds["Y_demo"]
        calibration = ds["calibration"]
        action_stats = ds["action_stats"]
        eval_cases = cases_for_task(pools_dir, task, "eval", record_video=True)

        for branch in ("mse", "nll"):
            feat_map = torch.load(task_out / f"practice_features_{branch}.pt", map_location="cpu", weights_only=True)
            corr_x, corr_y = [], []
            for cid, feat in feat_map.items():
                if cid in opd_labels:
                    lab = opd_labels[cid]
                    corr_x.append(feat)
                    corr_y.append(torch.tensor([lab["draw0"], lab["draw1"]], dtype=torch.float32))

            if len(corr_x) == 0:
                # 0 practice failures -> unchanged from demos-only!
                t_rep[f"eval_opd_{branch}"] = t_rep[f"eval_demos_{branch}"]
                t_rep[f"opd_used_{branch}"] = 0
                print(f"  {slug} OPD-{branch.upper()}: 0 practice failures -> unchanged ({t_rep[f'eval_opd_{branch}']}/10)", flush=True)
                continue

            X_all = torch.cat([X_demo, torch.stack(corr_x)], dim=0)
            Y_all = torch.cat([Y_demo, torch.stack(corr_y)], dim=0)
            origins = ["demo"] * len(X_demo) + ["correction"] * len(corr_x)

            # demo_to_correction=3.0 => exact 75% demo anchor mass / 25% OPD correction mass
            opd_head, opd_meta = train_native_head(
                X_all, Y_all, origins=origins, action_stats=action_stats,
                calibration=calibration, encoder_manifest=encoder.manifest,
                objective=branch, updates=args.updates, seed=7, batch_size=16,
                demo_to_correction=3.0,
            )
            save_native_checkpoint(
                task_out / f"opd_{branch}.pt", opd_head,
                encoder_manifest=encoder.manifest, training_metadata=opd_meta,
            )
            eval_res, _ = rollout_student_cases(
                encoder=encoder, head=opd_head, cases=eval_cases,
                out_dir=task_out / f"eval_opd_{branch}",
                native_python=args.native_python, pear_root=args.pear_root,
            )
            s_cnt = sum(r["success"] for r in eval_res)
            t_rep[f"eval_opd_{branch}"] = s_cnt
            t_rep[f"opd_used_{branch}"] = len(corr_x)
            print(
                f"  EVAL {slug} OPD-{branch.upper()} (+{len(corr_x)} corr states, 75% demo anchor): "
                f"{t_rep[f'eval_demos_{branch}']}/10 -> {s_cnt}/10",
                flush=True,
            )

        final_report["tasks"][slug] = t_rep
        save_json(run_dir / "final_report.json", final_report)

    # Compute aggregate totals across all evaluated tasks
    active = [v for v in final_report["tasks"].values() if not v.get("skipped")]
    final_report["aggregate"] = {
        "tasks_evaluated": len(active),
        "teacher_successes": sum(v["teacher_successes"] for v in active),
        "teacher_total": sum(v["teacher_total"] for v in active),
        "eval_untrained": sum(v["eval_untrained"] for v in active),
        "eval_demos_mse": sum(v["eval_demos_mse"] for v in active),
        "eval_demos_nll": sum(v["eval_demos_nll"] for v in active),
        "eval_opd_mse": sum(v["eval_opd_mse"] for v in active),
        "eval_opd_nll": sum(v["eval_opd_nll"] for v in active),
        "eval_total": sum(v["eval_total"] for v in active),
        "total_demo_states": sum(v["demo_states"] for v in active),
        "total_opd_states_mse": sum(v["opd_used_mse"] for v in active),
        "total_opd_states_nll": sum(v["opd_used_nll"] for v in active),
    }
    save_json(run_dir / "final_report.json", final_report)
    print("\n=== FINAL MULTI-TASK SUMMARY ===")
    print(json.dumps(final_report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sim-worker")

    c1 = sub.add_parser("collect-demos")
    c1.add_argument("--run-dir", required=True)
    c1.add_argument("--model-url", default="http://127.0.0.1:8012")
    c1.add_argument("--native-python", required=True)
    c1.add_argument("--pear-root", required=True)

    c2 = sub.add_parser("student-stage")
    c2.add_argument("--run-dir", required=True)
    c2.add_argument("--student-snapshot", required=True)
    c2.add_argument("--native-python", required=True)
    c2.add_argument("--pear-root", required=True)
    c2.add_argument("--updates", type=int, default=2000)

    c3 = sub.add_parser("label-opd")
    c3.add_argument("--run-dir", required=True)
    c3.add_argument("--model-url", default="http://127.0.0.1:8012")

    c4 = sub.add_parser("opd-retrain-eval")
    c4.add_argument("--run-dir", required=True)
    c4.add_argument("--student-snapshot", required=True)
    c4.add_argument("--native-python", required=True)
    c4.add_argument("--pear-root", required=True)
    c4.add_argument("--updates", type=int, default=2000)

    args = p.parse_args()
    if args.cmd == "sim-worker":
        sim_worker()
    elif args.cmd == "collect-demos":
        cmd_collect_demos(args)
    elif args.cmd == "student-stage":
        cmd_student_stage(args)
    elif args.cmd == "label-opd":
        cmd_label_opd(args)
    elif args.cmd == "opd-retrain-eval":
        cmd_opd_retrain_eval(args)


if __name__ == "__main__":
    main()
