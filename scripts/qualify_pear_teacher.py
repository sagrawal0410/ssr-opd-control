#!/usr/bin/env python3
"""Bounded reset-rollout qualification of a macro teacher on new LIBERO layouts.

Reuses the native layout generator and trajectory collector. This produces
teacher-usefulness evidence, not student training or an OPD improvement claim.
The first Object1 case is a smoke case; failure never silently removes it or
stops the remaining cases. Both teacher draws are retained and draw zero executes.

--prepare-only writes the exact plans and argv lists without starting a simulator
or making teacher requests. A normal invocation needs a new --output directory.
Use --fresh-root to reuse identical, verified pools between teacher candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_bounded(command: list[str], env: dict, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Qualification wall budget expired")
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        returncode = process.wait(timeout=remaining)
    except BaseException:
        # Include the collector's native simulator worker in bounded cleanup.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def parse_tasks(value: str) -> list[int]:
    tasks = [int(x.strip()) for x in value.split(",")]
    if not tasks or len(set(tasks)) != len(tasks) or any(t < 0 or t > 9 for t in tasks):
        raise argparse.ArgumentTypeError("tasks must be distinct LIBERO Object IDs 0–9")
    # Preserve the requested tasks, with Object1 first when present.
    return ([1] if 1 in tasks else []) + [t for t in tasks if t != 1]


def build_plan(template: dict, args, fresh_root: Path) -> dict:
    required = ("base_code_root", "pear_root", "native_python", "tokenizer_snapshot",
                "tokenizer_python")
    for key in required:
        if not template.get(key):
            raise ValueError(f"Template is missing {key}")
    ready = args.server_ready or template.get("server_ready")
    if not ready:
        raise ValueError("Supply --server-ready or server_ready in the template")
    plan = dict(template)
    for key in ("fresh_starts", "continuation_request"):
        plan.pop(key, None)
    plan.update(
        teacher_model=args.teacher_model, teacher_base_url=args.teacher_base_url,
        server_ready=str(Path(ready).resolve()),
        wall_seconds=args.wall_seconds, episode_wall_seconds=900,
        native_step_limit=280, max_macros=30, temperature=0.3,
        reasoning_effort="medium", ledger_turns=12, prior_reasoning_tokens=512,
        thinking_token_budget=6000, max_tokens=6400, context_limit=12288,
        first_case_is_pilot=False,
        cases=[dict(name=f"object{task}-seed{args.first_seed + i}", task_id=task,
                    trial_id=1000 + i, scene_seed=args.first_seed + i,
                    fresh_starts=str(fresh_root / f"object{task}" / "starts.npy"))
               for task in args.tasks for i in range(args.count)],
    )
    if template.get("completion_profile", "pear") == "qwen3_vl_instruct":
        plan.update(reasoning_effort=None, prior_reasoning_tokens=0,
                    thinking_token_budget=None, max_tokens=512, context_limit=8192)
    return plan


def validate_pool(path: Path, task: int, first_seed: int, count: int) -> None:
    meta = json.loads(path.with_suffix(".json").read_text())
    expected = dict(suite="libero_object", task_id=task, first_start=1000,
                    count=count, seeds=list(range(first_seed, first_seed + count)))
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{path}: {key} differs from this qualification")
    if not meta.get("checked") or not meta.get("check", {}).get("passed"):
        raise ValueError(f"{path}: native layout check did not pass")
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta.get("sha256"):
        raise ValueError(f"{path}: layout SHA256 mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--teacher-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--tasks", type=parse_tasks, default=parse_tasks("1,0,2"))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--server-ready")
    parser.add_argument("--wall-seconds", type=int, default=7200)
    parser.add_argument("--fresh-root", help="Reuse existing task pools; never regenerate them")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.count < 1 or args.first_seed < 0 or args.wall_seconds <= 0:
        parser.error("count must be >=1, first-seed >=0, wall-seconds >0")
    output = Path(args.output).resolve()
    fresh_root = Path(args.fresh_root).resolve() if args.fresh_root else output / "pools"
    template_path = Path(args.template).resolve()
    plan = build_plan(json.loads(template_path.read_text()), args, fresh_root)
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    generator = ROOT / "scripts/make_fresh_starts.py"
    collect = [sys.executable, str(ROOT / "scripts/collect_pear_trajectories.py"),
               "--plan", str(plan_path), "--output", str(output / "rollouts")]
    generators = [[sys.executable, str(generator), "--template", str(plan_path),
                   "--task", str(task), "--count", str(args.count),
                   "--first-seed", str(args.first_seed), "--out",
                   str(fresh_root / f"object{task}" / "starts.npy")]
                  for task in args.tasks] if not args.fresh_root else []
    (output / "commands.json").write_text(json.dumps(
        dict(generate=generators, collect=collect, samples_per_state=2,
             mode="prepared_only" if args.prepare_only else "execute",
             notes="No teacher training. Failed teacher episodes remain in the results."),
        indent=2) + "\n")
    if args.prepare_only:
        print(f"Prepared only; no simulator or teacher started: {plan_path}")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts"),
                                         env.get("PYTHONPATH", "")])
    deadline = time.monotonic() + args.wall_seconds
    for command in generators:
        run_bounded(command, env, deadline)
    for task in args.tasks:
        validate_pool(fresh_root / f"object{task}" / "starts.npy",
                      task, args.first_seed, args.count)
    remaining = deadline - time.monotonic()
    if remaining <= 30:
        raise TimeoutError("Qualification budget expired before teacher collection")
    # Also bound the collector externally; its own deadline respects the server lease.
    plan["wall_seconds"] = remaining
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    run_bounded(collect, env, deadline)
    print(f"Qualification finished: {output / 'rollouts/summary.json'}")


if __name__ == "__main__":
    main()
