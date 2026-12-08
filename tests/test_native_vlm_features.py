"""Boundary tests only: no GPU, network, teacher labels, or model downloads."""
import base64
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_features", ROOT / "scripts/native_vlm_features.py")
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def record():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[0, 0], image[-1, -1] = [255, 0, 0], [0, 0, 255]
    return dict(
        images=[base64.b64encode(png(image)).decode(),
                base64.b64encode(png(np.full_like(image, 71))).decode()],
        raw_state=dict(eef_pos=[0.2, -0.3, 0.4], eef_quat=[0., 0., 0., 1.],
                       gripper_qpos=[0.03, -0.02]),
        native_steps=0, reset_stabilization_steps=10, executed=[],
        action_space=n.ACTION_SPACE, instruction="put the cream cheese in the basket",
    )


def test_two_cameras_rotate_once_and_measured_state_units(record):
    before = copy.deepcopy(record)
    observation = n.native_observation(record)
    image = np.array(Image.open(io.BytesIO(base64.b64decode(observation.context["images"][0]))))
    np.testing.assert_array_equal(image[0, 0], [0, 0, 255])
    np.testing.assert_array_equal(image[-1, -1], [255, 0, 0])
    np.testing.assert_array_equal(
        np.array(Image.open(io.BytesIO(base64.b64decode(observation.context["images"][1])))), 71)
    assert observation.context["state"] == dict(
        arm=dict(x=20., y=-30., z=40., roll=0., pitch=0., yaw=0.), gripper=dict(width=5.))
    assert observation.context["gripper_command"] == 1.  # Actual reset action was -1/open.
    assert "previous_transition" not in observation.context
    assert before == record
    with pytest.raises(ValueError, match="not a macro"):
        n.native_observation(observation.context)  # Cannot apply adapter twice.


def test_actual_last_native_command_not_width_and_consistent_telemetry(record):
    record.update(native_steps=16, executed=[dict(native_step=16,
                  action=[0., 0., 0., 0., 0., 0., 1.], after_state=copy.deepcopy(record["raw_state"]))])
    assert n.native_observation(record).context["gripper_command"] == -1.
    # Gripper can still be physically open immediately after issuing CLOSE.
    assert n.native_observation(record).context["state"]["gripper"]["width"] == 5.
    with pytest.raises(ValueError, match="contradicts"):
        n.native_observation(record, last_native_command=-1.)
    record["executed"][-1]["native_step"] = 15
    with pytest.raises(ValueError, match="does not end"):
        n.native_observation(record)
    record["executed"][-1]["native_step"] = 16
    record["executed"][-1]["after_state"]["eef_pos"][0] += 0.01
    with pytest.raises(ValueError, match="after_state differs"):
        n.native_observation(record)


def test_missing_command_fails_even_when_width_looks_closed(record):
    record.update(native_steps=16, executed=[])
    record["raw_state"]["gripper_qpos"] = [0., 0.]
    with pytest.raises(ValueError, match="Missing actual"):
        n.native_observation(record)
    assert n.native_observation(record, last_native_command=1.).context["gripper_command"] == -1.
    with pytest.raises(ValueError, match="finite"):
        n.native_observation(record, last_native_command=float("nan"))


def rpy_matrix(rpy):
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


@pytest.mark.parametrize("angles", [[0.5, -0.4, 1.1], [-1., np.pi/2, 0.7],
                                    [0.3, -np.pi/2, -0.9], [np.pi, 0., 0.]])
def test_xyzw_fixed_axis_rotation_including_gimbal_lock(angles):
    r, p, y = np.array(angles) / 2
    q = np.array([
        np.sin(r)*np.cos(p)*np.cos(y) - np.cos(r)*np.sin(p)*np.sin(y),
        np.cos(r)*np.sin(p)*np.cos(y) + np.sin(r)*np.cos(p)*np.sin(y),
        np.cos(r)*np.cos(p)*np.sin(y) - np.sin(r)*np.sin(p)*np.cos(y),
        np.cos(r)*np.cos(p)*np.cos(y) + np.sin(r)*np.sin(p)*np.sin(y),
    ])
    np.testing.assert_allclose(rpy_matrix(n.quaternion_xyzw_to_rpy(q)), rpy_matrix(angles), atol=1e-7)
    np.testing.assert_allclose(n.quaternion_xyzw_to_rpy(q), n.quaternion_xyzw_to_rpy(-q))


def archive(record, folder):
    folder.mkdir()
    saved = copy.deepcopy(record)
    saved["images"] = []
    for i, value in enumerate(record["images"]):
        name, data = f"camera-{i}.png", base64.b64decode(value)
        (folder / name).write_bytes(data)
        saved["images"].append(dict(file=name, sha256=hashlib.sha256(data).hexdigest()))
    path = folder / "observation.json"
    path.write_text(json.dumps(saved))
    return path


def test_archive_hashes_and_input_hash_excludes_teacher_and_outcomes(record, tmp_path):
    path = archive(record, tmp_path / "query-000")
    loaded = n.load_archived_observation(path)
    assert loaded == record
    original = n.input_sha256(n.native_observation(loaded))
    loaded.update(success=True, reward=1., teacher_draws=["not an input"], pool_sha256="other")
    assert n.input_sha256(n.native_observation(loaded)) == original
    loaded["instruction"] += " carefully"
    assert n.input_sha256(n.native_observation(loaded)) != original
    (path.parent / "camera-0.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        n.load_archived_observation(path)


def test_wrapper_requires_cuda_current_continuous_and_native_manifest(monkeypatch, tmp_path):
    captured = {}

    def fake_init(self, model_id, **kwargs):
        captured.update(model_id=model_id, **kwargs)
        self.manifest = dict(feature_schema="macro-v4", feature_dim=1549)
        self.feature_dim = 1549
        self.model = torch.nn.Linear(1, 1)
        self.processor = type("Processor", (), {"image_processor": object()})()

    monkeypatch.setattr(n.FrozenVLMEncoder, "__init__", fake_init)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    snapshot = tmp_path / ("models--" + n.MODELS["500m"][0].replace("/", "--")) / "snapshots" / n.MODELS["500m"][1]
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    encoder = n.NativeFrozenVLMEncoder(snapshot)
    assert captured["device"] == "cuda" and captured["state_encoding"] == "continuous"
    assert captured["history_mode"] == "none" and captured["revision"] == n.MODELS["500m"][1]
    assert encoder.manifest["pose_frame"] == "world"
    assert encoder.manifest["native_input_schema"] == n.INPUT_SCHEMA
    assert encoder.manifest["model_id"] == n.MODELS["500m"][0]
    assert encoder.manifest["runtime"]["torch"] == str(torch.__version__)
    assert encoder.manifest["runtime"]["transformers"]
    assert encoder.manifest["runtime"]["encoding_dtype"] == "float16"
    assert "snapshot_path" not in encoder.manifest  # Portable between ORCD and local PC.
    with pytest.raises(ValueError, match="requires CUDA"):
        n.NativeFrozenVLMEncoder(tmp_path, device="cpu")
    with pytest.raises(ValueError, match="legacy macro"):
        encoder.encode(n.Observation(np.zeros(1), {}))


def test_renamed_snapshot_needs_existing_matching_download_proof(tmp_path):
    revision = n.MODELS["500m"][1]
    metadata = tmp_path / ".cache/huggingface/download"
    metadata.mkdir(parents=True)
    for name, data in (("config.json", b"{}"), ("model.safetensors", b"test-weight-data")):
        path = tmp_path / name
        path.write_bytes(data)
        os.utime(path, (1000, 1000))
        etag = (hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
                if name.endswith(".json") else hashlib.sha256(data).hexdigest())
        (metadata / (name + ".metadata")).write_text(f"{revision}\n{etag}\n1000\n")
    assert n.verify_snapshot(tmp_path, "500m") == "matching-HF-local-download-receipts"
    with pytest.raises(ValueError, match="revision mismatch"):
        n.verify_snapshot(tmp_path, "256m")
    (tmp_path / "config.json").write_text('{"tampered":true}')
    os.utime(tmp_path / "config.json", (1000, 1000))
    with pytest.raises(ValueError, match="content mismatch"):
        n.verify_snapshot(tmp_path, "500m")
    (metadata / "config.json.metadata").unlink()
    with pytest.raises(ValueError, match="Missing existing"):
        n.verify_snapshot(tmp_path, "500m")


def test_cache_reuse_is_input_specific_and_has_no_labels_or_fitted_stats(record, tmp_path):
    class Encoder:
        feature_dim = 2
        manifest = {"native_input_schema": n.INPUT_SCHEMA}
        calls = 0

        def encode(self, obs):
            self.calls += 1
            return np.array([obs.context["state"]["arm"]["x"], obs.context["gripper_command"]])

    path = archive(record, tmp_path / "query-000")
    encoder = Encoder()
    first = n.encode_archives([path], encoder)
    assert encoder.calls == 1 and first["features"].shape == (1, 2)
    assert set(first) == {"schema", "encoder_manifest", "features", "rows", "normalization"}
    assert first["normalization"] == "none"
    cache = tmp_path / "features.pt"
    torch.save(first, cache)
    torch.testing.assert_close(n.encode_archives([path], encoder, reuse=cache)["features"], first["features"])
    assert encoder.calls == 1
    first["encoder_manifest"] = {"feature_schema": "legacy macro"}
    torch.save(first, cache)
    with pytest.raises(ValueError, match="Incompatible cached"):
        n.encode_archives([path], encoder, reuse=cache)
