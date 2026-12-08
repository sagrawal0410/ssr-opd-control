#!/usr/bin/env python3
"""Bounded, teacher-free native student rollouts and exact teacher-action replay.

Plan: split, student{model,snapshot,device}, checkpoints[{name,path}], cases,
native_python, pear_root, wall_seconds, episode_wall_seconds, execution_steps
(default16). Every checkpoint runs the same cases. --replay-episode instead checks archived native actions and
states without loading a VLM. Optional feature_cache checks cached/live parity.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from native_vlm_features import (
    ACTION_SPACE,
    CACHE_SCHEMA,
    NativeFrozenVLMEncoder,
    input_sha256,
    load_archived_observation,
    native_observation,
)
from qualify_mindpi_teacher import CHUNK, HORIZON, append, save, sha, validate_pool
from smolvla_libero_baseline import NativeClient, archive_observation, simulator_environment
from ssr_opd.native_chunk import load_native_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def execution_steps(plan):
    steps = plan.get("execution_steps", CHUNK)
    if type(steps) is not int or not 1 <= steps <= CHUNK:
        raise ValueError("execution_steps must be an integer in [1,16]")
    return steps


class SimulationClient(NativeClient):
    def __init__(self, plan, folder, deadline):
        self.deadline = deadline
        self.log = (Path(folder) / "simulator.log").open("wb")
        environment = simulator_environment(dict(plan, repository_root=str(ROOT)))
        Path(environment["XDG_RUNTIME_DIR"]).mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            self.process = subprocess.Popen(
                [plan["native_python"], str(ROOT / "scripts/qualify_mindpi_teacher.py"), "sim-worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=environment)
        except BaseException:
            self.log.close()
            raise
        self.buffer = b""


def validate_plan(plan, *, replay=False):
    execution_steps(plan)
    if plan.get("split") not in {"train", "gate", "report", "diagnostic"}:
        raise ValueError("Declare split=train/gate/report/diagnostic explicitly")
    for key, default in (("wall_seconds", 1800), ("episode_wall_seconds", 300)):
        if not 0 < float(plan.get(key, default)) <= 7200:
            raise ValueError(f"Require bounded {key} in (0,7200]")
    cases = plan["cases"]
    identities = [(c["task_id"], c["trial_id"], c["scene_seed"]) for c in cases]
    if not cases or len(set(identities)) != len(cases):
        raise ValueError("Require unique nonempty fresh-pool cases")
    for case in cases:
        if case.get("split", plan["split"]) != plan["split"]:
            raise ValueError("Case split differs from run split")
        validate_pool(case)
    if replay:
        return
    checkpoints = plan["checkpoints"]
    names = [c["name"] for c in checkpoints]
    if (not names or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", x) for x in names)):
        raise ValueError("Require unique safe checkpoint names")
    if torch.device(plan["student"].get("device", "cuda")).type != "cuda":
        raise ValueError("Student encoding must use CUDA")


def require_manifest(encoder, payload, head):
    if payload["encoder_manifest"] != encoder.manifest or head.feature_dim != encoder.feature_dim:
        raise ValueError("Checkpoint/live encoder manifest or dimension mismatch")


def _sync(encoder):
    device = getattr(encoder, "device", torch.device("cpu"))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _peak(encoder):
    device = getattr(encoder, "device", torch.device("cpu"))
    return (int(torch.cuda.max_memory_allocated(device))
            if torch.device(device).type == "cuda" else 0)


def state_errors(expected, actual):
    """Per-field maximum errors; meters and quaternion components stay separate."""
    errors = {}
    for key, size in (("eef_pos", 3), ("eef_quat", 4), ("gripper_qpos", 2)):
        a, b = np.asarray(expected[key]), np.asarray(actual[key])
        if a.shape != (size,) or b.shape != (size,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid measured state in native trace")
        errors[key] = float(np.abs(a - b).max())
    return errors


def state_error(expected, actual):
    return max(state_errors(expected, actual).values())


def check_transition(before, after, requested):
    """Reject dropped, reordered, or silently changed native actions/states."""
    trace = after["executed"]
    count = after["native_steps"] - before["native_steps"]
    if not 1 <= count <= len(requested) or count != len(trace):
        raise ValueError("Native execution length differs from returned trace")
    state = before["raw_state"]
    for index, row in enumerate(trace):
        if row["native_step"] != before["native_steps"] + index + 1:
            raise ValueError("Native step sequence mismatch")
        np.testing.assert_allclose(row["action"], requested[index], rtol=0, atol=1e-7)
        if state_error(state, row["before_state"]) > 1e-9:
            raise ValueError("Native trace state chain mismatch")
        if index + 1 < count and (row["success"] or row["scene_done"]):
            raise ValueError("Native actions executed after terminal state")
        state = row["after_state"]
    if state_error(state, after["raw_state"]) > 1e-9:
        raise ValueError("Native final state mismatch")
    if count < len(requested) and not after["done"]:
        raise ValueError("Short native chunk without terminal state")
    if (after["action_space"] != ACTION_SPACE or after["native_step_limit"] != HORIZON
            or not 0 <= after["native_steps"] <= HORIZON
            or bool(after["success"]) != bool(trace[-1]["success"])
            or bool(after["done"]) != bool(after["success"] or trace[-1]["scene_done"]
                                          or after["native_steps"] == HORIZON)):
        raise ValueError("Native action contract/outcome mismatch")
    return trace


def feature_parity(encoder, head, cache_path, *, limit=3):
    """Check known archived inputs before interpreting closed-loop differences."""
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if cache.get("schema") != CACHE_SCHEMA or cache["encoder_manifest"] != encoder.manifest:
        raise ValueError("Feature parity cache manifest differs from live encoder")
    checks = []
    for index, row in enumerate(cache["rows"][:limit]):
        obs = native_observation(load_archived_observation(row["observation_path"]))
        if input_sha256(obs) != row["input_sha256"]:
            raise ValueError("Feature parity archive input hash changed")
        live = torch.as_tensor(encoder.encode(obs), dtype=torch.float32).cpu()
        stored = cache["features"][index].float()
        feature_delta = float((live - stored).abs().max())
        torch.testing.assert_close(live, stored, atol=1e-5, rtol=1e-4)
        a, b = head.deterministic_actions(live[None]), head.deterministic_actions(stored[None])
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        checks.append(dict(observation_path=row["observation_path"],
                           feature_max_abs=feature_delta, action_max_abs=float((a-b).abs().max())))
    if not checks:
        raise ValueError("Feature parity cache is empty")
    return checks


def run_episode(plan, case, folder, encoder, head, checkpoint, deadline,
                client_factory=SimulationClient):
    """Run one student-only episode; preserve failures and all own-policy inputs."""
    prefix = execution_steps(plan)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(case=case, split=plan["split"], checkpoint_sha256=checkpoint["sha256"],
                  success=False, status="not_started", native_steps=0, student_queries=0,
                  teacher_queries=0, forecast_horizon=CHUNK, execution_steps=prefix,
                  video=str(folder / "rollout.mp4"))
    client, obs = None, None
    rows, features, latencies = [], [], []
    try:
        if time.time() >= deadline:
            raise TimeoutError("Student rollout wall budget exhausted")
        client = client_factory(plan, folder, deadline)
        obs = client.call(dict(command="reset", case=case, output=str(folder)))
        if obs["native_steps"] != 0 or obs["native_step_limit"] != HORIZON:
            raise ValueError("Native reset/horizon mismatch")
        result["status"] = "running"
        while not obs["done"]:
            if time.time() >= deadline:
                raise TimeoutError("Student rollout wall budget exhausted")
            query = result["student_queries"]
            directory = folder / f"query-{query:03d}"
            archive_observation(directory, obs)
            _sync(encoder)
            started = time.perf_counter()
            encoded_obs = native_observation(obs)
            feature = torch.as_tensor(encoder.encode(encoded_obs), dtype=torch.float32).cpu()
            _sync(encoder)
            encoded_at = time.perf_counter()
            actions = head.deterministic_actions(feature[None])[0].detach().cpu()
            finished = time.perf_counter()
            if (actions.shape != (CHUNK, 7) or not torch.isfinite(actions).all()
                    or not ((actions[:, 6] == -1) | (actions[:, 6] == 1)).all()):
                raise ValueError("Student must produce one finite native 16x7 chunk")
            # Check against this checkpoint's released native action bounds.
            head.normalizer.normalize(actions)
            digest = input_sha256(encoded_obs)
            rows.append(dict(observation_path=str((directory / "observation.json").resolve()),
                             input_sha256=digest, native_steps=obs["native_steps"]))
            features.append(feature)
            requested = actions[:min(prefix, HORIZON - obs["native_steps"])].tolist()
            receipt = dict(owner="student", split=plan["split"], query=query,
                           checkpoint_sha256=checkpoint["sha256"], source_input_sha256=digest,
                           native_step_before=obs["native_steps"], native_actions=actions.tolist(),
                           forecast_horizon=CHUNK, execution_steps=prefix,
                           requested_actions=requested, executed_steps=0, teacher_queries=0,
                           encoding_latency_ms=1000*(encoded_at-started),
                           action_latency_ms=1000*(finished-encoded_at),
                           student_latency_ms=1000*(finished-started))
            save(directory / "student-action.json", receipt)
            if time.time() >= deadline:
                raise TimeoutError("Deadline reached before executing student chunk")
            after = client.call(dict(command="step", actions=requested))
            trace = check_transition(obs, after, requested)
            receipt.update(native_step_after=after["native_steps"], executed_steps=len(trace),
                           success=bool(after["success"]))
            save(directory / "student-action.json", receipt)
            append(folder / "telemetry.jsonl", receipt)
            for row in trace:
                append(folder / "student-steps.jsonl", dict(row, owner="student", query=query,
                       forecast_horizon=CHUNK, execution_steps=prefix,
                       teacher_queries_so_far=0, student_latency_ms=receipt["student_latency_ms"]))
            latencies.append(receipt["student_latency_ms"])
            obs = after
            result.update(success=bool(obs["success"]), native_steps=obs["native_steps"],
                          student_queries=query+1)
            save(folder / "progress.json", result)
        result["status"] = ("success" if obs["success"] else "native_horizon"
                            if obs["native_steps"] == HORIZON else "scene_done")
    except Exception as exc:
        result.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        if obs is not None:
            try:
                archive_observation(folder / "final-observation", obs)
            except Exception as exc:
                result["archive_error"] = f"{type(exc).__name__}: {exc}"
        result.update(student_latency_p50_ms=float(np.median(latencies)) if latencies else None,
                      peak_cuda_bytes=_peak(encoder))
        save(folder / "result.json", result)
    return result, rows, features


def replay_episode(plan, source, output, deadline, client_factory=SimulationClient):
    """Replay actually executed actions, not unexecuted suffixes of teacher forecasts."""
    source, output = Path(source), Path(output)
    expected_result = json.loads((source / "result.json").read_text())
    identity = lambda c: (c["task_id"], c["trial_id"], c["scene_seed"])
    matches = [c for c in plan["cases"] if identity(c) == identity(expected_result["case"])]
    if len(matches) != 1:
        raise ValueError("Replay plan must include the exact archived task/trial/seed")
    case = matches[0]
    original = load_archived_observation(source / "query-000/observation.json")
    _, pool = validate_pool(case)
    if original["pool_sha256"] != pool["sha256"]:
        raise ValueError("Replay fresh-pool bytes differ from recorded teacher episode")
    chunks = [json.loads(line)["steps"] for line in (source / "native-steps.jsonl").read_text().splitlines()]
    if not chunks:
        raise ValueError("No actual native actions available to replay")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(mode="native-action-replay", source=str(source.resolve()), case=case,
                  split="diagnostic", teacher_queries=0, student_queries=0,
                  passed=False, success=False, native_steps=0,
                  strict_state_parity=True, step_outcome_parity=True, task_outcome_parity=False,
                  strict_state_tolerance={"eef_pos": 1e-6, "eef_quat": 1e-6, "gripper_qpos": 1e-6},
                  state_error_units={"eef_pos": "meters", "eef_quat": "xyzw components",
                                     "gripper_qpos": "meters"},
                  max_state_abs_error={"eef_pos": 0., "eef_quat": 0., "gripper_qpos": 0.},
                  first_state_mismatches=[])

    def compare_states(old, new, step, boundary):
        errors = state_errors(old, new)
        for field, error in errors.items():
            result["max_state_abs_error"][field] = max(result["max_state_abs_error"][field], error)
            if error > result["strict_state_tolerance"][field]:
                result["strict_state_parity"] = False
                if len(result["first_state_mismatches"]) < 10:
                    result["first_state_mismatches"].append(dict(native_step=step, boundary=boundary,
                                                               field=field, max_abs_error=error))

    client = None
    try:
        client = client_factory(plan, output, deadline)
        obs = client.call(dict(command="reset", case=case, output=str(output)))
        compare_states(original["raw_state"], obs["raw_state"], 0, "reset")
        for query, expected in enumerate(chunks):
            if not 1 <= len(expected) <= CHUNK:
                raise ValueError("Recorded native chunk has invalid length")
            archive_observation(output / f"query-{query:03d}", obs)
            requested = [row["action"] for row in expected]
            after = client.call(dict(command="step", actions=requested))
            actual = check_transition(obs, after, requested)
            if len(actual) != len(expected):
                result["step_outcome_parity"] = False
                raise ValueError("Replay terminated at a different native step")
            for old, new in zip(expected, actual, strict=True):
                compare_states(old["before_state"], new["before_state"], new["native_step"], "before")
                compare_states(old["after_state"], new["after_state"], new["native_step"], "after")
                if (old["native_step"] != new["native_step"] or old["success"] != new["success"]
                        or old["scene_done"] != new["scene_done"]):
                    result["step_outcome_parity"] = False
            obs = after
            result.update(native_steps=obs["native_steps"], success=bool(obs["success"]))
        result["task_outcome_parity"] = (result["native_steps"] == expected_result["native_steps"]
                                         and result["success"] == expected_result["success"])
        archive_observation(output / "final-observation", obs)
        result["passed"] = (result["strict_state_parity"] and result["step_outcome_parity"]
                             and result["task_outcome_parity"])
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        save(output / "replay-result.json", result)
    return result


def run(plan, output, *, replay=None):
    validate_plan(plan, replay=replay is not None)
    output = Path(output).resolve()
    deadline = time.time() + float(plan.get("wall_seconds", 1800))
    if replay is not None:
        return replay_episode(plan, replay, output, deadline)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", plan)
    student = plan["student"]
    encoder = NativeFrozenVLMEncoder(student["snapshot"], model=student.get("model", "500m"),
                                    device=student.get("device", "cuda"))
    torch.cuda.reset_peak_memory_stats(encoder.device)
    heads = []
    for item in plan["checkpoints"]:
        head, payload = load_native_checkpoint(item["path"])
        require_manifest(encoder, payload, head)
        heads.append((dict(item, sha256=sha(item["path"])), head))
    summary = dict(mode="student-only", split=plan["split"], teacher_queries=0,
                   encoder_manifest=encoder.manifest, horizon=HORIZON, chunk_steps=CHUNK,
                   forecast_horizon=CHUNK, execution_steps=execution_steps(plan), checkpoints=[])
    for checkpoint, head in heads:
        folder = output / checkpoint["name"]
        folder.mkdir()
        save(folder / "plan.json", plan)
        if plan.get("feature_cache"):
            save(folder / "feature-parity.json", feature_parity(encoder, head, plan["feature_cache"]))
        results, rows, features = [], [], []
        for case in plan["cases"]:
            episode_deadline = min(deadline, time.time()+float(plan.get("episode_wall_seconds", 300)))
            episode = folder / f"object{case['task_id']}-seed{case['scene_seed']}"
            result, new_rows, new_features = run_episode(plan, case, episode, encoder, head,
                                                        checkpoint, episode_deadline)
            results.append(result)
            rows.extend(new_rows)
            features.extend(new_features)
            save(folder / "summary.json", dict(checkpoint=checkpoint, episodes=results,
                 forecast_horizon=CHUNK, execution_steps=execution_steps(plan),
                 successes=sum(r["success"] and r["status"] == "success" for r in results),
                 completed=sum(r["status"] in {"success", "native_horizon"} for r in results),
                 requested=len(plan["cases"]), teacher_queries=0))
            if rows:
                torch.save(dict(schema=CACHE_SCHEMA, encoder_manifest=encoder.manifest,
                    features=torch.stack(features), rows=rows, normalization="none"), folder / "features.pt")
        summary["checkpoints"].append(json.loads((folder / "summary.json").read_text()))
        save(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--replay-episode", help="Saved teacher/student episode; no VLM or teacher calls")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    validate_plan(plan, replay=args.replay_episode is not None)

    def expired(signum, frame):
        raise TimeoutError("Native rollout hard wall limit reached")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, float(plan.get("wall_seconds", 1800)) + 30)
    try:
        print(json.dumps(run(plan, args.output, replay=args.replay_episode), indent=2))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
