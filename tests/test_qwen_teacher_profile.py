"""Non-PEAR protocol and CPU budget guards; no weights, network, or GPU."""
import base64
import io
import json
import os
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from ssr_opd import vlm_prompt_budget as budget
from ssr_opd.pear import PearTeacher, encode_action
from ssr_opd.types import Observation

MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def image_data():
    stream = io.BytesIO()
    Image.new("RGB", (512, 512)).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def payload(count=2):
    return dict(model=MODEL, max_tokens=512, messages=[dict(role="user", content=[
        dict(type="image_url", image_url=dict(url="data:image/png;base64," + image_data()))
        for _ in range(count)
    ])])


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / budget.PINNED_MODELS[MODEL]
    path.mkdir()
    for name in ("tokenizer_config.json", "tokenizer.json", "preprocessor_config.json"):
        (path / name).write_text("{}")
    (path / "config.json").write_text('{"model_type":"qwen3_vl"}')
    (path / "chat_template.jinja").write_text("candidate template")
    (path / "merges.txt").write_text("candidate merges")
    return path


def counted(counter, request, tokens=100):
    images, hashes = budget._decode_images(request, counter.image_limit)
    return dict(prompt_tokens=tokens, image_count=len(images), images_sha256=hashes,
                image_grid_thw=[[1, 30, 30]] * len(images),
                request_sha256=budget._digest(budget._json_bytes(request)),
                assets_sha256=counter.manifest["assets_sha256"],
                transformers_version=counter.manifest["transformers_version"],
                counter_source_sha256=counter.manifest["counter_source_sha256"],
                rendered_prompt_sha256="a" * 64,
                generation_requests=0, loaded_model_weights=False, device="cpu")


@pytest.mark.parametrize("count", [2, 4])
def test_candidate_assets_grids_and_exact_request_are_bound(snapshot, monkeypatch, count):
    counter = budget.QwenPromptBudget(snapshot, 1024, model_id=MODEL)
    request = payload(count)
    original = deepcopy(request)

    def run(command, **kwargs):
        assert command[:4] == [sys.executable, "-I", "-B", budget.__file__]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["input"] == budget._json_bytes(request)
        return SimpleNamespace(stdout=json.dumps(counted(counter, request)))

    monkeypatch.setattr(subprocess, "run", run)
    result = counter.validate(request)
    assert request == original
    assert result["image_grid_thw"] == [[1, 30, 30]] * count
    assert result["total_token_budget"] == 612
    assert "preprocessor_config.json" in counter.manifest["assets_sha256"]
    assert "merges.txt" in counter.manifest["assets_sha256"]
    # Mutation or addition of processor overrides invalidates the bound profile.
    (snapshot / "special_tokens_map.json").write_text("{}")
    with pytest.raises(ValueError, match="assets or source changed"):
        counter.validate(request)


def test_context_overflow_and_unrelated_count_fail(snapshot, monkeypatch):
    counter = budget.QwenPromptBudget(snapshot, 1024, model_id=MODEL)
    request = payload()
    result = counted(counter, request, tokens=513)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps(result)))
    with pytest.raises(ValueError, match="plus output exceeds"):
        counter.validate(request)
    result["request_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="not bound"):
        counter.validate(request)


def test_revision_and_model_identity_fail_before_worker(snapshot):
    with pytest.raises(ValueError, match="Unsupported"):
        budget.QwenPromptBudget(snapshot, 1024, model_id="another/model")
    with pytest.raises(ValueError, match="exact pinned"):
        budget.QwenPromptBudget(snapshot, 1024, model_id="Qwen/Qwen3-VL-4B-Instruct")


def test_32b_uses_its_own_revision_and_processor_binding(snapshot, tmp_path, monkeypatch):
    model = "Qwen/Qwen3-VL-32B-Instruct"
    revision = "0cfaf48183f594c314753d30a4c4974bc75f3ccb"
    path = tmp_path / revision
    path.mkdir()
    for asset in snapshot.iterdir():
        (path / asset.name).write_bytes(asset.read_bytes())
    # Different assets must be bound as 32B's own configuration, not 8B's hashes.
    (path / "config.json").write_text(json.dumps(dict(
        model_type="qwen3_vl", architectures=["Qwen3VLForConditionalGeneration"],
        text_config=dict(hidden_size=5120, num_hidden_layers=64))))
    counter = budget.QwenPromptBudget(path, 8192, model_id=model)
    request = payload()
    request["model"] = model
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps(counted(counter, request))))
    result = counter.validate(request)
    assert result["counter_manifest"]["model_id"] == model
    assert result["counter_manifest"]["revision"] == revision
    assert result["assets_sha256"]["config.json"] != budget._assets(snapshot)["config.json"]
    with pytest.raises(ValueError, match="exact pinned"):
        budget.QwenPromptBudget(path, 8192, model_id=MODEL)
    with pytest.raises(ValueError, match="exact pinned"):
        budget.QwenPromptBudget(snapshot, 8192, model_id=model)


def test_worker_uses_candidate_native_processor_and_no_generation(snapshot, monkeypatch):
    events = []

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True)
            assert messages[0]["content"][0]["type"] == "image"
            events.append("template")
            return "candidate rendered text"

        def __call__(self, **kwargs):
            assert kwargs == dict(text=["candidate rendered text"], images=kwargs["images"],
                                  return_tensors="pt", truncation=False, padding=False)
            events.append("processor")
            return dict(input_ids=torch.zeros(1, 123, dtype=torch.long),
                        image_grid_thw=torch.tensor([[1, 30, 30]] * 2))

    def load(path, **kwargs):
        assert path == snapshot
        assert kwargs == dict(local_files_only=True, trust_remote_code=False)
        events.append("load processor")
        return Processor()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        __version__="5.10.4", AutoProcessor=SimpleNamespace(from_pretrained=load)))
    result = budget._count_payload(snapshot, payload(), image_limit=4,
                                   transformers_version="5.10.4")
    assert result["prompt_tokens"] == 123 and result["device"] == "cpu"
    assert result["generation_requests"] == 0 and not result["loaded_model_weights"]
    assert events == ["load processor", "template", "processor"]
    with pytest.raises(ValueError, match="runtime differs"):
        budget._count_payload(snapshot, payload(), image_limit=4, transformers_version="wrong")


def test_real_isolated_worker_does_not_shadow_stdlib(tmp_path):
    (tmp_path / "types.py").write_text("raise RuntimeError('shadow types')")
    completed = subprocess.run(
        budget.worker_command(sys.executable, tmp_path, image_limit=4,
                              transformers_version="5.10.4"),
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(tmp_path), HF_HUB_OFFLINE="0"),
        input=b"{}", capture_output=True, timeout=20,
    )
    assert completed.returncode == 1
    assert completed.stderr.decode().strip() == "Offline CPU-only worker environment is required"


def make_teacher(tmp_path, **overrides):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True, exist_ok=True)
    (folder.parent / "system_prompt.md").write_text("{environment}TASK {instruction}")
    (folder / "environment_prompt.md").write_text("camera orientation")
    calls = []
    counter = SimpleNamespace(manifest=dict(
        kind="qwen3-vl-offline-token-budget-v1", model_id=MODEL,
        revision=budget.PINNED_MODELS[MODEL], max_model_len=10240,
    ), validate=lambda payload: calls.append(deepcopy(payload)))
    settings = dict(samples=2, temperature=.3, max_tokens=512, context_mode="one_transition",
                    completion_profile="qwen3_vl_instruct", prompt_budget=counter,
                    top_p=.95, top_k=-1, repetition_penalty=1., enable_thinking=False,
                    preserve_thinking=False, transport=httpx.MockTransport(lambda request:
                        httpx.Response(200, json=dict(data=[dict(id=MODEL, root=MODEL,
                                                               max_model_len=10240)]))))
    settings.update(overrides)
    return PearTeacher("http://test.invalid/v1", MODEL, str(tmp_path), **settings), calls


def test_instruct_payload_omits_pear_kwargs_and_exposes_model_profile(tmp_path):
    teacher, calls = make_teacher(tmp_path)
    obs = Observation(np.zeros(7), dict(
        instruction="lift", state=encode_action(np.zeros(7)), images=[image_data()] * 2,
        native_steps=0, native_step_limit=280, gripper_command=1,
        robot_episode_id="episode", robot_observation_id=0, previous_transition=None,
    ))
    try:
        request = teacher.build_payload(obs, 2)
        assert "chat_template_kwargs" not in request and "thinking_token_budget" not in request
        assert request["n"] == 2 and request["temperature"] == .3
        assert request["ignore_eos"] is False and request["top_k"] == -1
        assert calls == [request]
        assert teacher.request_manifest["completion_profile"] == "qwen3_vl_instruct"
        assert teacher.healthcheck() == [MODEL]
        system = request["messages"][0]["content"]
        assert "COMPLETE ACTION SCHEMA" in system
        assert '"roll":0,"pitch":0,"yaw":0' in system
        assert "even when only the gripper changes" in system
    finally:
        teacher.close()


@pytest.mark.parametrize("override", [
    dict(reasoning_effort="medium"), dict(thinking_token_budget=100),
    dict(enable_thinking=True), dict(preserve_thinking=True), dict(top_k=None),
    dict(prompt_budget=None), dict(context_mode="legacy"), dict(samples=1),
    dict(temperature=float("nan")),
])
def test_instruct_rejects_ambiguous_or_pear_protocols(tmp_path, override):
    with pytest.raises(ValueError):
        make_teacher(tmp_path, **override)


def test_default_pear_still_requires_its_explicit_thinking_contract(tmp_path):
    with pytest.raises(ValueError, match="explicit settings"):
        make_teacher(tmp_path, completion_profile="pear")


def test_qwen_does_not_accept_reasoning_history_or_processor_overrides(snapshot):
    counter = budget.QwenPromptBudget(snapshot, 1024, model_id=MODEL)
    request = payload()
    request["messages"][0]["reasoning"] = "prior PEAR reasoning"
    with pytest.raises(ValueError, match="cannot carry PEAR reasoning"):
        counter.validate(request)
    request = payload()
    request["mm_processor_kwargs"] = {"max_pixels": 262144}
    with pytest.raises(ValueError, match="native non-thinking"):
        counter.validate(request)
