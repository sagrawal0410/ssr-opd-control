"""Serving identity and bounded local-only defaults without loading a GPU."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "qwen_local_lease", Path(__file__).parents[1] / "scripts/qwen_local_lease.py")
lease = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lease)


@pytest.fixture
def snapshot(tmp_path):
    return make_snapshot(tmp_path)


def make_snapshot(tmp_path, model="8B"):
    name, revision, _ = lease.model_identity(model)
    path = tmp_path / ("models--" + name.replace("/", "--")) / "snapshots" / revision
    path.mkdir(parents=True)
    for name, value in {
        "config.json": {"model_type": "qwen3_vl"},
        "tokenizer.json": {}, "tokenizer_config.json": {}, "preprocessor_config.json": {},
        "model.safetensors.index.json": {"weight_map": {"weight": "model-00001.safetensors"}},
    }.items():
        (path / name).write_text(json.dumps(value))
    (path / "model-00001.safetensors").write_bytes(b"test-weight-file")
    return path


def test_native_processor_command_and_model_identity(snapshot):
    command = lease.server_command(Path("/venv/bin/python"), snapshot, .9)
    assert command[:5] == ["/venv/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", str(snapshot)]
    expected = {"--tokenizer": str(snapshot), "--served-model-name": lease.ALIAS,
                "--host": "127.0.0.1", "--port": "8000", "--dtype": "bfloat16",
                "--max-model-len": "8192", "--max-num-seqs": "2",
                "--max-num-batched-tokens": "1024", "--mm-processor-cache-gb": "0"}
    for flag, value in expected.items():
        assert command[command.index(flag) + 1] == value
    assert json.loads(command[command.index("--limit-mm-per-prompt") + 1]) == {"image": 4, "video": 0}
    assert "--enforce-eager" in command
    for forbidden in ("--mm-processor-kwargs", "--reasoning-parser", "--default-chat-template-kwargs",
                      "--quantization", "--cpu-offload-gb"):
        assert forbidden not in command


def test_environment_preserves_driver_override_order(snapshot):
    parent = {"PATH": "/compat/bin:/usr/bin", "LD_LIBRARY_PATH": "/compat/lib:/other/lib",
              "__EGL_VENDOR_LIBRARY_FILENAMES": "/compat/egl.json"}
    env = lease.launch_environment(snapshot, Path("/venv/nvidia/cu13"), parent)
    assert env["LD_LIBRARY_PATH"] == "/compat/lib:/other/lib:/venv/nvidia/cu13/lib"
    assert env["PATH"] == "/venv/nvidia/cu13/bin:/compat/bin:/usr/bin"
    assert env["__EGL_VENDOR_LIBRARY_FILENAMES"] == "/compat/egl.json"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_HUB_CACHE"] == str(snapshot.parent.parent.parent)
    assert parent["LD_LIBRARY_PATH"] == "/compat/lib:/other/lib"


@pytest.mark.parametrize("wall,startup,utilization", [
    (119, 30, .9), (14401, 600, .9), (1800, 29, .9), (1800, 1201, .9),
    (600, 600, .9), (1800, 600, float("nan")), (1800, 600, .96),
])
def test_invalid_lease_bounds_fail(wall, startup, utilization):
    with pytest.raises(ValueError):
        lease.validate_bounds(wall, startup, utilization)


def test_valid_short_lease_reserves_shutdown():
    lease.validate_bounds(120, 30, .9)
    lease.validate_bounds(1800, 600, .9)


def test_live_models_fail_closed(snapshot):
    model = dict(id=lease.ALIAS, root=str(snapshot), max_model_len=8192)
    lease.validate_models({"data": [model]}, snapshot)
    for field, wrong in [("id", "pear"), ("root", "another-checkpoint"), ("max_model_len", 12288)]:
        with pytest.raises(ValueError, match="Unexpected live"):
            lease.validate_models({"data": [dict(model, **{field: wrong})]}, snapshot)


def test_snapshot_checks_pin_and_weight_completeness(snapshot):
    assert lease.validate_snapshot(snapshot)["weight_shards"] == ["model-00001.safetensors"]
    (snapshot / "model-00001.safetensors").unlink()
    with pytest.raises(ValueError, match="checkpoint shard"):
        lease.validate_snapshot(snapshot)
    with pytest.raises(ValueError, match="exact pinned"):
        lease.validate_snapshot(snapshot.parent / "main")


def test_prepare_only_never_queries_gpu_or_launches(monkeypatch, snapshot, tmp_path):
    output = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["qwen_local_lease.py", "--snapshot", str(snapshot),
                                     "--python", sys.executable, "--output", str(output), "--prepare-only"])
    def forbidden(*args, **kwargs):
        raise AssertionError("Preparation must not query runtime/GPU or launch a server")
    monkeypatch.setattr(lease, "runtime_info", forbidden)
    monkeypatch.setattr(lease, "idle_preflight", forbidden)
    monkeypatch.setattr(lease.subprocess, "Popen", forbidden)
    lease.main()
    manifest = json.loads((output / "launch.json").read_text())
    assert manifest["prepare_only"] and manifest["native_processor"]
    assert manifest["expected_versions"] == lease.VERSIONS
    assert not (output / "ready.json").exists()
    with pytest.raises(FileExistsError):
        lease.main()


def test_occupied_gpu_never_killed(monkeypatch):
    answers = iter([GPU_INVENTORY, json.dumps([GPU_ZERO]), f"{GPU_ZERO}, 12345\n"])
    monkeypatch.setattr(lease.subprocess, "check_output", lambda *a, **k: next(answers))
    monkeypatch.setattr(lease.os, "killpg", lambda *a: pytest.fail("Must not kill unrelated processes"))
    with pytest.raises(RuntimeError, match="existing compute processes"):
        lease.idle_preflight(Path("/venv/bin/python"), {})


def test_runtime_version_pin_rejects_transformers_drift(monkeypatch, tmp_path):
    toolkit = tmp_path / "cu13"
    (toolkit / "bin").mkdir(parents=True)
    (toolkit / "lib").mkdir()
    (toolkit / "bin/nvcc").write_text("test compiler")
    info = dict(versions={**lease.VERSIONS, "torch": "2.13.0+cu130"}, toolkit=str(toolkit))
    monkeypatch.setattr(lease.subprocess, "check_output", lambda *a, **k: json.dumps(info))
    assert lease.runtime_info(Path("/venv/bin/python"))["versions"]["torch"] == "2.13.0+cu130"
    info["versions"]["transformers"] = "5.22.2"
    with pytest.raises(ValueError, match="Expected transformers==5.10.4"):
        lease.runtime_info(Path("/venv/bin/python"))


def test_32b_pin_and_live_identity(tmp_path):
    snapshot = make_snapshot(tmp_path, "32B")
    name, revision, alias = lease.model_identity("32B")
    assert name == "Qwen/Qwen3-VL-32B-Instruct"
    assert revision == "0cfaf48183f594c314753d30a4c4974bc75f3ccb"
    assert alias == "Qwen-Qwen3-VL-32B-Instruct-0cfaf48"
    assert lease.model_identity(name) == (name, revision, alias)
    lease.validate_snapshot(snapshot, "32B")
    with pytest.raises(ValueError, match="exact pinned"):
        lease.validate_snapshot(snapshot, "8B")
    command = lease.server_command(Path("/venv/bin/python"), snapshot, .9, "32B")
    assert command[command.index("--served-model-name") + 1] == alias
    assert command[command.index("--max-model-len") + 1] == "8192"
    assert command[command.index("--max-num-seqs") + 1] == "2"
    assert "--mm-processor-kwargs" not in command
    lease.validate_models({"data": [dict(id=alias, root=str(snapshot), max_model_len=8192)]}, snapshot, "32B")


GPU_ZERO = "GPU-11111111-1111-1111-1111-111111111111"
GPU_ONE = "GPU-22222222-2222-2222-2222-222222222222"
GPU_INVENTORY = f"0, {GPU_ZERO}\n1, {GPU_ONE}\n"


def test_slurm_remapped_ordinal_resolves_actual_uuid():
    env = {"SLURM_JOB_ID": "42", "SLURM_JOB_GPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}
    assert lease.allocated_gpu_uuids(GPU_INVENTORY, [GPU_ONE.removeprefix("GPU-")], env) == {GPU_ONE}
    env["SLURM_STEP_GPUS"] = GPU_ONE
    assert lease.allocated_gpu_uuids(GPU_INVENTORY, [GPU_ONE], env) == {GPU_ONE}


@pytest.mark.parametrize("visible,env", [
    ([GPU_ZERO, GPU_ONE], {}),
    ([GPU_ZERO], {"SLURM_JOB_ID": "42", "SLURM_JOB_GPUS": "1"}),
    ([GPU_ONE], {"SLURM_JOB_ID": "42"}),
    ([GPU_ONE], {"SLURM_JOB_ID": "42", "SLURM_JOB_GPUS": "N/A"}),
])
def test_ambiguous_or_mismatched_allocation_fails_closed(visible, env):
    with pytest.raises(RuntimeError):
        lease.allocated_gpu_uuids(GPU_INVENTORY, visible, env)


def test_other_jobs_gpu_does_not_block_allocation(monkeypatch):
    answers = iter([GPU_INVENTORY, json.dumps([GPU_ONE]), f"{GPU_ZERO}, 12345\n"])
    monkeypatch.setattr(lease.subprocess, "check_output", lambda *a, **k: next(answers))
    monkeypatch.setattr(lease.os, "killpg", lambda *a: pytest.fail("Must not kill unrelated processes"))
    class VacantPort:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def settimeout(self, *_): pass
        def connect_ex(self, *_): return 111
    monkeypatch.setattr(lease.socket, "socket", VacantPort)
    env = {"SLURM_JOB_ID": "42", "SLURM_JOB_GPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}
    result = lease.idle_preflight(Path("/venv/bin/python"), env)
    assert result["cuda_visible_gpu_uuids"] == [GPU_ONE]
    assert result["allocated_compute_processes"] == []


def test_slurm_cgroup_minor_number_maps_physical_gpu_six():
    diagnostics = {}
    env = {"SLURM_JOB_ID": "32181808", "SLURM_JOB_GPUS": "6", "CUDA_VISIBLE_DEVICES": "0"}
    assert lease.allocated_gpu_uuids(f"0, {GPU_ONE}, 6\n", [GPU_ONE], env, diagnostics) == {GPU_ONE}
    assert "index/minor" in diagnostics["mapping_rationale"][-1]


@pytest.mark.parametrize("cvd", ["0", "6", GPU_ONE])
def test_single_cgroup_gpu_allows_verified_ordinal_remap(cvd):
    diagnostics = {}
    env = {"SLURM_JOB_ID": "32181808", "SLURM_JOB_GPUS": "6", "CUDA_VISIBLE_DEVICES": cvd}
    assert lease.allocated_gpu_uuids(f"0, {GPU_ONE}\n", [GPU_ONE], env, diagnostics) == {GPU_ONE}
    assert "single cgroup-visible" in diagnostics["mapping_rationale"][-1]


@pytest.mark.parametrize("inventory,allocation,cvd", [
    (f"0, {GPU_ONE}\n", "6", ""),
    (f"0, {GPU_ONE}\n", "6", "0,1"),
    (f"0, {GPU_ONE}\n", "6", "4"),
    (f"0, {GPU_ONE}\n", "6,7", "0"),
    (GPU_INVENTORY, "6", "0"),
    (f"0, {GPU_ZERO}, 1\n1, {GPU_ONE}, 0\n", "1", "0"),
])
def test_cgroup_fallback_does_not_relax_ambiguous_mapping(inventory, allocation, cvd):
    env = {"SLURM_JOB_ID": "42", "SLURM_JOB_GPUS": allocation, "CUDA_VISIBLE_DEVICES": cvd}
    with pytest.raises(RuntimeError):
        lease.allocated_gpu_uuids(inventory, [GPU_ONE], env)


def test_failed_gpu_mapping_saves_raw_diagnostics(monkeypatch, tmp_path):
    answers = iter([GPU_INVENTORY, json.dumps([GPU_ONE])])
    monkeypatch.setattr(lease.subprocess, "check_output", lambda *a, **k: next(answers))
    output = tmp_path / "gpu-preflight.json"
    env = {"SLURM_JOB_ID": "42", "SLURM_JOB_GPUS": "6", "CUDA_VISIBLE_DEVICES": "0"}
    with pytest.raises(RuntimeError, match="allocation token"):
        lease.idle_preflight(Path("/venv/bin/python"), env, output)
    diagnostics = json.loads(output.read_text())
    assert diagnostics["raw_nvidia_smi_inventory"] == GPU_INVENTORY
    assert diagnostics["raw_cuda_visible_uuids"] == [GPU_ONE]
    assert diagnostics["selected_gpu_uuids"] == [GPU_ONE]
    assert diagnostics["slurm_job_gpus"] == "6"
    assert diagnostics["cuda_visible_devices"] == "0"
    assert diagnostics["error"]["type"] == "RuntimeError"
