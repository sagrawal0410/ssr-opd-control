#!/usr/bin/env python3
"""Bounded local Qwen3-VL teacher serving; never downloads weights or sends robot requests.

--prepare-only checks the pinned snapshot and writes the exact command without
querying a GPU or starting a server. Runtime package pins are checked on launch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

MODELS = {
    "8B": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    "32B": ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"),
}
MODEL, REVISION = MODELS["8B"]
ALIAS = MODEL.replace("/", "-") + "-" + REVISION[:7]
VERSIONS = {"vllm": "0.28.0", "transformers": "5.10.4", "torch": "2.13.0"}
CONTEXT = 8192
CLEANUP_SECONDS = 35


def save(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_bounds(wall: int, startup: int, utilization: float) -> None:
    if not 120 <= wall <= 14400 or not 30 <= startup <= 1200:
        raise ValueError("wall must be 120–14400 seconds; startup must be 30–1200 seconds")
    if startup + CLEANUP_SECONDS + 30 > wall:
        raise ValueError("Lease must reserve startup, 30 seconds of dispatch, and 35 seconds of cleanup")
    if not math.isfinite(utilization) or not 0 < utilization <= .95:
        raise ValueError("GPU utilization must be finite and in (0, 0.95]")


def model_identity(model: str = "8B") -> tuple[str, str, str]:
    if model not in MODELS:
        model = next(key for key, (name, _) in MODELS.items() if name == model)
    name, revision = MODELS[model]
    return name, revision, name.replace("/", "-") + "-" + revision[:7]


def validate_snapshot(snapshot: Path, model: str = "8B") -> dict:
    name, revision, _ = model_identity(model)
    if (snapshot.name != revision or snapshot.parent.name != "snapshots"
            or snapshot.parent.parent.name != "models--" + name.replace("/", "--")):
        raise ValueError("Use the exact pinned Hugging Face cache snapshot directory")
    required = ["config.json", "tokenizer.json", "tokenizer_config.json",
                "model.safetensors.index.json"]
    for name in required:
        if not (snapshot / name).is_file():
            raise ValueError(f"Incomplete pinned snapshot: missing {name}")
    if not any((snapshot / name).is_file() for name in
               ("processor_config.json", "preprocessor_config.json")):
        raise ValueError("Pinned native processor configuration is missing")
    config = json.loads((snapshot / "config.json").read_text())
    if config.get("model_type") != "qwen3_vl" or config.get("quantization_config"):
        raise ValueError("Expected the official unquantized Qwen3-VL checkpoint")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = sorted(set(index.get("weight_map", {}).values()))
    if not shards:
        raise ValueError("Empty checkpoint shard index")
    for name in shards:
        path = snapshot / name
        if Path(name).is_absolute() or ".." in Path(name).parts or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing, empty, or invalid checkpoint shard: {name}")
    return {"snapshot": str(snapshot), "weight_shards": shards, "model_type": config["model_type"]}


def server_command(python: Path, snapshot: Path, utilization: float, model: str = "8B") -> list[str]:
    # No mm_processor_kwargs or PEAR reasoning/chat-template overrides: the
    # tokenizer and processor loaded from this snapshot define the exact inputs.
    return [str(python), "-m", "vllm.entrypoints.cli.main", "serve", str(snapshot),
            "--tokenizer", str(snapshot), "--served-model-name", model_identity(model)[2],
            "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16",
            "--max-model-len", str(CONTEXT), "--max-num-seqs", "2",
            "--max-num-batched-tokens", "1024", "--gpu-memory-utilization", str(utilization),
            "--mm-processor-cache-gb", "0", "--limit-mm-per-prompt", '{"image":4,"video":0}',
            "--generation-config", "auto", "--enforce-eager"]


def runtime_info(python: Path) -> dict:
    program = ("import json,sysconfig,importlib.metadata as m; "
               "print(json.dumps({'versions':{k:m.version(k) for k in " + repr(list(VERSIONS)) +
               "},'toolkit':sysconfig.get_paths()['purelib']+'/nvidia/cu13'}))")
    data = json.loads(subprocess.check_output([str(python), "-c", program], text=True, timeout=30))
    for package, expected in VERSIONS.items():
        if data["versions"].get(package, "").split("+", 1)[0] != expected:
            raise ValueError(f"Expected {package}=={expected}; found {data['versions'].get(package)}")
    toolkit = Path(data["toolkit"])
    if not (toolkit / "bin/nvcc").is_file() or not (toolkit / "lib").is_dir():
        raise ValueError(f"Isolated CUDA toolkit is incomplete: {toolkit}")
    return data


def launch_environment(snapshot: Path, toolkit: Path, parent: dict[str, str]) -> dict[str, str]:
    env = dict(parent)
    # Driver-compat libraries inherited from with_nvidia_compat.sh must retain
    # precedence; append the CUDA toolkit, which supplies compiler/runtime libs.
    inherited = env.get("LD_LIBRARY_PATH", "")
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_CACHE=str(snapshot.parent.parent.parent), PYTHONUNBUFFERED="1",
               VLLM_USE_FLASHINFER_SAMPLER="0", MAX_JOBS="4", CUDA_HOME=str(toolkit),
               PATH=str(toolkit / "bin") + os.pathsep + env.get("PATH", ""),
               LD_LIBRARY_PATH=(inherited + os.pathsep if inherited else "") + str(toolkit / "lib"))
    return env


def validate_models(body: dict, snapshot: Path, model: str = "8B") -> None:
    entries = body.get("data", [])
    if (len(entries) != 1 or entries[0].get("id") != model_identity(model)[2]
            or entries[0].get("root") != str(snapshot)
            or entries[0].get("max_model_len") != CONTEXT):
        raise ValueError("Unexpected live Qwen model alias, snapshot root, or context limit")


def allocated_gpu_uuids(inventory: str, visible: list[str], env: dict[str, str],
                        diagnostics: dict | None = None) -> set[str]:
    """Map actual CUDA UUIDs to physical GPUs, including Slurm's remapped ordinal 0.

    The server is single-GPU. Requiring one visible GPU avoids quietly selecting
    an unintended device. Explicit Slurm IDs are global physical IDs, whereas
    CUDA_VISIBLE_DEVICES ordinals can be cgroup-local and must not be reused here.
    """
    import uuid
    def canonical(value: str) -> str:
        value = value.strip()
        return "GPU-" + str(uuid.UUID(value.removeprefix("GPU-")))
    indices, minors, rows = {}, {}, []
    for line in inventory.splitlines():
        if line.strip():
            fields = [v.strip() for v in line.split(",")]
            if len(fields) not in (2, 3):
                raise RuntimeError("Unexpected nvidia-smi GPU inventory format")
            index, device_uuid = fields[:2]
            device_uuid = canonical(device_uuid)
            if index in indices or device_uuid in indices.values():
                raise RuntimeError("Duplicate GPU inventory entries are ambiguous")
            indices[index] = device_uuid
            minor = fields[2] if len(fields) == 3 else None
            if minor is not None and minor.isdecimal():
                if minor in minors:
                    raise RuntimeError("Duplicate GPU minor numbers are ambiguous")
                minors[minor] = device_uuid
            rows.append(dict(index=index, uuid=device_uuid, minor_number=minor))
    selected = {canonical(device_uuid) for device_uuid in visible}
    if diagnostics is not None:
        diagnostics.update(parsed_inventory=rows, selected_gpu_uuids=sorted(selected))
    if len(visible) != 1 or len(selected) != 1 or not selected <= set(indices.values()):
        raise RuntimeError("Cannot verify exactly one CUDA-visible GPU against nvidia-smi")
    rationale = ["one CUDA-visible UUID matches nvidia-smi inventory"]
    if env.get("SLURM_JOB_ID"):
        allocation = env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS")
        if allocation:
            allocated = set()
            tokens = [token.strip() for token in allocation.split(",")]
            for token in tokens:
                if token.startswith("GPU-"):
                    allocated.add(canonical(token))
                    rationale.append("Slurm allocation UUID")
                else:
                    matches = {mapping[token] for mapping in (indices, minors) if token in mapping}
                    if len(matches) > 1:
                        raise RuntimeError("Slurm ordinal matches conflicting GPU index/minor mappings")
                    if matches:
                        allocated.update(matches)
                        rationale.append("Slurm ordinal matches nvidia-smi index/minor number")
                        continue
                    cvd = env.get("CUDA_VISIBLE_DEVICES", "").strip()
                    # Slurm's physical ordinal may be hidden by the job cgroup:
                    # observed job 32181808 exposed GPU 6 as the sole NVML index 0.
                    # Permit this only when all three views identify one device,
                    # and CUDA visibility names that local/global ordinal or UUID.
                    visibility_matches = cvd in {*indices, token, *selected}
                    if (len(rows) == len(tokens) == 1 and token.isdecimal()
                            and visibility_matches):
                        allocated.update(selected)
                        rationale.append("single Slurm allocation + single cgroup-visible NVML/CUDA UUID; "
                                         "CUDA visibility confirms remapped ordinal")
                    else:
                        raise RuntimeError(f"Cannot verify Slurm GPU allocation token: {token!r}")
            if not selected <= allocated:
                raise RuntimeError("CUDA-visible GPU does not match the explicit Slurm allocation")
        elif not env.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Slurm allocation has neither explicit GPU IDs nor CUDA visibility metadata")
    if diagnostics is not None:
        diagnostics["mapping_rationale"] = rationale
    return selected


def idle_preflight(python: Path, env: dict[str, str], diagnostics_path: Path | None = None) -> dict:
    diagnostics = dict(slurm_job_id=env.get("SLURM_JOB_ID"),
                       slurm_job_gpus=env.get("SLURM_JOB_GPUS"),
                       slurm_step_gpus=env.get("SLURM_STEP_GPUS"),
                       cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES"))
    try:
        return _idle_preflight(python, env, diagnostics)
    except BaseException as exc:
        diagnostics["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        # Persist raw allocation/inventory/probe evidence even when mapping fails.
        if diagnostics_path is not None:
            save(diagnostics_path, diagnostics)


def _idle_preflight(python: Path, env: dict[str, str], diagnostics: dict) -> dict:
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,minor_number", "--format=csv,noheader,nounits"],
            text=True, timeout=10, env=env, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        diagnostics["minor_number_query_error"] = str(exc.stderr)
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True, timeout=10, env=env)
    diagnostics["raw_nvidia_smi_inventory"] = inventory
    # Run this short probe in a separate process; it exits before occupancy is
    # checked, and uses the same CUDA visibility/driver libraries as the server.
    probe = ("import json,torch; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
             "for i in range(torch.cuda.device_count())]))")
    visible = json.loads(subprocess.check_output([str(python), "-c", probe],
                                                text=True, timeout=30, env=env))
    diagnostics["raw_cuda_visible_uuids"] = visible
    selected = allocated_gpu_uuids(inventory, visible, env, diagnostics)
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10, env=env)
    diagnostics["raw_compute_processes"] = processes
    occupied = []
    for line in processes.splitlines():
        if line.strip():
            device_uuid, pid = (v.strip() for v in line.split(",", 1))
            if device_uuid in selected:
                occupied.append(pid)
    diagnostics["allocated_compute_processes"] = occupied
    if occupied:
        raise RuntimeError(f"Allocated GPU has existing compute processes {occupied}; no processes killed")
    with socket.socket() as sock:
        sock.settimeout(2)
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError("Port 8000 already occupied; refusing to reuse or kill another server")
    return {"cuda_visible_gpu_uuids": sorted(selected), "allocated_compute_processes": occupied,
            "mapping_rationale": diagnostics["mapping_rationale"],
            "slurm_job_id": env.get("SLURM_JOB_ID"),
            "slurm_gpu_ids": env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS"),
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, *(name for name, _ in MODELS.values())], default="8B")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--python", required=True, help="Existing vLLM Python executable; no environment installation")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    parser.add_argument("--startup-seconds", type=int, default=600)
    parser.add_argument("--gpu-utilization", type=float, default=.90)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    validate_bounds(args.wall_seconds, args.startup_seconds, args.gpu_utilization)
    # Do not resolve a venv executable symlink to system Python: its lexical
    # environment path controls Python's site-packages selection.
    python, snapshot, output = (Path(p).absolute() for p in (args.python, args.snapshot, args.output))
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("--python must name an existing executable")
    model_name, revision, alias = model_identity(args.model)
    cache = validate_snapshot(snapshot, args.model)
    command = server_command(python, snapshot, args.gpu_utilization, args.model)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model=model_name, revision=revision, served_model_name=alias,
                    command=command, cache=cache, expected_versions=VERSIONS,
                    native_processor=True, context_limit=CONTEXT, prepare_only=args.prepare_only,
                    wall_seconds=args.wall_seconds, startup_seconds=args.startup_seconds,
                    cleanup_reserve_seconds=CLEANUP_SECONDS)
    save(output / "launch.json", manifest)
    if args.prepare_only:
        print(f"Prepared only; no runtime/GPU probe or server: {output / 'launch.json'}")
        return
    process, error, ready, stop = None, None, False, False
    started, mono = time.time(), time.monotonic()
    end, dispatch = mono + args.wall_seconds, mono + args.wall_seconds - CLEANUP_SECONDS
    def requested_stop(*_):
        nonlocal stop
        stop = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, requested_stop)
    try:
        runtime = runtime_info(python)
        env = launch_environment(snapshot, Path(runtime["toolkit"]), os.environ)
        runtime["gpu_preflight"] = idle_preflight(python, env, output / "gpu-preflight.json")
        save(output / "runtime.json", runtime)
        if stop:
            return
        if time.monotonic() >= min(dispatch, mono + args.startup_seconds):
            raise RuntimeError("Preflight exhausted the startup/dispatch bound; no server launched")
        with (output / "server.log").open("xb") as log:
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(output / "process.json", dict(supervisor_pid=os.getpid(), server_pid=process.pid,
             started_epoch=started, dispatch_deadline=started + args.wall_seconds - CLEANUP_SECONDS,
             cleanup_deadline=started + args.wall_seconds))
        while not stop and process.poll() is None and time.monotonic() < mono + args.startup_seconds:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                    if response.status != 200:
                        raise OSError("Qwen health endpoint not ready")
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as response:
                    models = json.load(response)
                validate_models(models, snapshot, args.model)
                save(output / "ready.json", dict(ready_epoch=time.time(), models=models,
                     model=model_name, revision=revision,
                     dispatch_deadline=started + args.wall_seconds - CLEANUP_SECONDS,
                     cleanup_deadline=started + args.wall_seconds))
                ready = True
                break
            except OSError:
                time.sleep(1)
        if not ready and not stop:
            raise RuntimeError("Qwen failed to become ready within its startup bound; inspect server.log")
        while ready and not stop and time.monotonic() < dispatch:
            if process.poll() is not None:
                raise RuntimeError(f"Qwen server exited during lease: {process.returncode}")
            time.sleep(1)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if process is not None:
            for sig, grace in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=max(0, min(grace, end - time.monotonic())))
                except subprocess.TimeoutExpired:
                    pass
        save(output / "closed.json", dict(closed_epoch=time.time(), ready=ready, error=error,
             server_exit=process.returncode if process else None, stop_requested=stop,
             within_bound=time.monotonic() <= end, requests_issued_by_supervisor=0))
    if error:
        raise RuntimeError(error)


if __name__ == "__main__":
    main()
