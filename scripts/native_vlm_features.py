#!/usr/bin/env python3
"""Current-only frozen VLM features for native LIBERO observations, never PEAR macros.

Encode archived MindPI query observations with a local pinned SmolVLM snapshot.
This cache contains no action labels or learned normalization; fit calibration on
TRAIN downstream and reuse that calibration for validation and later budgets.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ssr_opd.types import Observation
from ssr_opd.vlm import FrozenVLMEncoder

MODELS = {
    "256m": ("HuggingFaceTB/SmolVLM-256M-Instruct",
             "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"),
    "500m": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
             "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
    "2.2b": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct",
             "be92141c8d0ceb98596a923c308ac2bbb4a7c466"),
}
ACTION_SPACE = "native_LIBERO_relative_OSC_POSE"
INPUT_SCHEMA = "native-libero-world-current-observation-v1"
CACHE_SCHEMA = "native-libero-vlm-features-v1"


def verify_snapshot(snapshot, model):
    """Require immutable HF cache identity or HF's existing local-download receipts."""
    snapshot = Path(snapshot).resolve()
    model_id, revision = MODELS[model]
    if not snapshot.is_dir() or not (snapshot / "config.json").is_file():
        raise ValueError("Supply an existing pinned local model snapshot")
    expected_repo = "models--" + model_id.replace("/", "--")
    if (snapshot.name == revision and snapshot.parent.name == "snapshots"
            and snapshot.parent.parent.name == expected_repo):
        return "exact-HF-repository-snapshot-path"
    weights = list(snapshot.glob("*.safetensors")) + list(snapshot.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError("Pinned snapshot has no local model weights")
    # HF local_dir download receipts contain commit, etag, and download timestamp.
    files = sorted(set(weights + [p for p in snapshot.iterdir()
                                 if p.suffix in {".json", ".txt", ".model"} and p.is_file()]))
    for path in files:
        metadata = snapshot / ".cache/huggingface/download" / (path.name + ".metadata")
        if not metadata.is_file():
            raise ValueError(f"Missing existing HF download proof: {path.name}")
        proof = metadata.read_text().splitlines()
        if len(proof) < 3 or proof[0] != revision:
            raise ValueError(f"HF download revision mismatch: {path.name}")
        # Same one-second filesystem tolerance used by huggingface_hub receipts.
        if path.stat().st_mtime > float(proof[2]) + 1.:
            raise ValueError(f"File modified after pinned download: {path.name}")
        if path.suffix in {".json", ".txt", ".model"}:
            data = path.read_bytes()
            digest = (hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
                      if len(proof[1]) == 40 else hashlib.sha256(data).hexdigest())
            if digest != proof[1]:
                raise ValueError(f"HF download content mismatch: {path.name}")
    return "matching-HF-local-download-receipts"


def encoder_runtime(encoder):
    import PIL
    import transformers

    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    def class_name(value):
        return None if value is None else type(value).__module__ + "." + type(value).__qualname__

    return dict(torch=str(torch.__version__), transformers=transformers.__version__,
                torchvision=version("torchvision"), tokenizers=version("tokenizers"),
                pillow=PIL.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                encoding_dtype="float16", attention="sdpa",
                model_class=class_name(encoder.model),
                processor_class=class_name(encoder.processor),
                image_processor_class=class_name(encoder.processor.image_processor),
                tokenizer_class=class_name(getattr(encoder.processor, "tokenizer", None)))


def _vector(value, length, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Expected finite {name}[{length}]")
    return result


def quaternion_xyzw_to_rpy(value):
    """Fixed-axis RPY, R = Rz(yaw) Ry(pitch) Rx(roll), in the world frame."""
    q = _vector(value, 4, "eef_quat")
    norm = np.linalg.norm(q)
    if not np.isclose(norm, 1., atol=1e-4, rtol=0):
        raise ValueError("eef_quat must be a unit xyzw quaternion")
    x, y, z, w = q / norm
    rot = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    sp = np.clip(-rot[2, 0], -1., 1.)
    if abs(sp) < 1. - 1e-9:
        return np.array([np.arctan2(rot[2, 1], rot[2, 2]), np.arcsin(sp),
                         np.arctan2(rot[1, 0], rot[0, 0])])
    return np.array([0., np.arcsin(sp), np.arctan2(-rot[0, 1], rot[1, 1])])


def last_native_gripper_command(record, explicit=None):
    """Recover actual past control, never guess command from measured jaw width.

    The qualifier resets with ten open native actions (-1). Subsequent query
    observations retain the executed action trace ending at the current step.
    An explicit command supports live callers but cannot contradict this trace.
    """
    step = record["native_steps"]
    if type(step) is not int or step < 0:
        raise ValueError("native_steps must be a nonnegative integer")
    candidates = [] if explicit is None else [(float(explicit), "explicit")]
    if isinstance(explicit, bool):
        raise ValueError("Gripper command must be a numeric native actuator value")
    trace = record.get("executed", [])
    if trace:
        last = trace[-1]
        if last["native_step"] != step or step == 0:
            raise ValueError("Executed action trace does not end at this observation")
        action = _vector(last["action"], 7, "executed native action")
        # A stale or differently indexed trace must not supply the current command.
        for field, size in (("eef_pos", 3), ("eef_quat", 4), ("gripper_qpos", 2)):
            if not np.array_equal(_vector(last["after_state"][field], size, field),
                                  _vector(record["raw_state"][field], size, field)):
                raise ValueError("Executed action after_state differs from current raw_state")
        candidates.append((float(action[-1]), "executed[-1].action[-1]"))
    elif step == 0 and record.get("reset_stabilization_steps") == 10:
        candidates.append((-1., "qualifier_reset_ten_open_actions"))
    if not candidates:
        raise ValueError("Missing actual previous native gripper command; width is not a command")
    if any(not np.isfinite(v) or not -1 <= v <= 1 for v, _ in candidates):
        raise ValueError("Native gripper command must be finite in [-1, 1]")
    if any(v != candidates[0][0] for v, _ in candidates):
        raise ValueError("Explicit gripper command contradicts native control evidence")
    return candidates[0][0]


def native_observation(record, *, last_native_command=None):
    """Convert the qualifier wire observation to the existing encoder's inputs."""
    if record.get("action_space") != ACTION_SPACE:
        raise ValueError("Expected native LIBERO observation, not a macro context")
    instruction = record["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Expected nonempty task instruction")
    images = record["images"]
    if not isinstance(images, list) or len(images) != 2:
        raise ValueError("Expected raw agentview and wrist images, in that order")
    rotated = []
    for encoded in images:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            if image.mode != "RGB" or image.size != (256, 256):
                raise ValueError("Native camera input must be unrotated 256x256 RGB")
            output = io.BytesIO()
            image.transpose(Image.Transpose.ROTATE_180).save(output, format="PNG")
            rotated.append(base64.b64encode(output.getvalue()).decode("ascii"))
    state = record["raw_state"]
    xyz = _vector(state["eef_pos"], 3, "eef_pos") * 100.
    rpy = quaternion_xyzw_to_rpy(state["eef_quat"])
    jaws = _vector(state["gripper_qpos"], 2, "gripper_qpos")
    command = last_native_gripper_command(record, last_native_command)
    context = dict(
        native_input_schema=INPUT_SCHEMA, images=rotated, instruction=instruction,
        state=dict(arm=dict(zip(("x", "y", "z", "roll", "pitch", "yaw"),
                                np.concatenate((xyz, rpy)).tolist(), strict=True)),
                   gripper=dict(width=float((jaws[0] - jaws[1]) * 100.))),
        gripper_command=-command,
    )
    return Observation(np.empty(0, dtype=np.float32), context)


def input_sha256(observation):
    """Hash exactly the encoder-visible input; outcomes and teacher draws are excluded."""
    data = json.dumps(observation.context, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def load_archived_observation(path):
    path = Path(path)
    record = json.loads(path.read_text())
    images = record["images"]
    if len(images) != 2:
        raise ValueError("Archive must contain two native cameras")
    encoded = []
    for index, item in enumerate(images):
        if item["file"] != f"camera-{index}.png":
            raise ValueError("Unexpected native camera file/order")
        data = (path.parent / item["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("Native camera SHA256 mismatch")
        encoded.append(base64.b64encode(data).decode("ascii"))
    record["images"] = encoded
    return record


class NativeFrozenVLMEncoder(FrozenVLMEncoder):
    def __init__(self, snapshot, *, model="500m", device="cuda", spatial_side=16):
        if model not in MODELS:
            raise ValueError(f"Unknown native student. Choose from {tuple(MODELS)}")
        if torch.device(device).type != "cuda":
            raise ValueError("Native VLM encoding requires CUDA; no silent CPU fallback")
        snapshot = Path(snapshot).resolve()
        self.snapshot_proof = verify_snapshot(snapshot, model)
        model_id, revision = MODELS[model]
        # Absolute existing local path, offline Transformers: never fetch model files.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        super().__init__(str(snapshot), revision=revision, device=device,
                         spatial_side=spatial_side, state_encoding="continuous",
                         history_mode="none")
        self.snapshot_path = str(snapshot)
        self.manifest.update(
            model_id=model_id, revision=revision,
            runtime=encoder_runtime(self),
            feature_schema="native-libero-world-current-vlm-continuous-proprio-v1",
            native_input_schema=INPUT_SCHEMA, history_mode="none",
            camera_transform="raw 256 RGB -> rotate180 exactly once -> FrozenVLMEncoder",
            pose_frame="world", position_source="measured eef_pos meters * 100 -> cm",
            orientation_source="measured xyzw -> fixed-axis RPY, Rz Ry Rx",
            width_source="measured (gripper_qpos[0] - gripper_qpos[1]) meters * 100 -> cm",
            gripper_command=dict(
                source="actual last native action or verified open reset; never jaw width",
                native_semantics="+1 close, -1 open", encoder_semantics="-1 close, +1 open",
                conversion="negate native command", required=True, range=[-1, 1]),
        )

    def encode(self, observation):
        if observation.context.get("native_input_schema") != INPUT_SCHEMA:
            raise ValueError("Native encoder rejects legacy macro observations")
        return super().encode(observation)

    def encode_native(self, record, *, last_native_command=None):
        return self.encode(native_observation(record, last_native_command=last_native_command))


def encode_archives(paths, encoder, *, reuse=None):
    """Features-only cache. Row order follows paths; reuse requires an exact manifest."""
    cached = {}
    if reuse is not None:
        old = torch.load(reuse, map_location="cpu", weights_only=True)
        if old.get("schema") != CACHE_SCHEMA or old.get("encoder_manifest") != encoder.manifest:
            raise ValueError("Incompatible cached encoder (including legacy macro features)")
        if old["features"].shape != (len(old["rows"]), encoder.feature_dim):
            raise ValueError("Invalid cached feature shape")
        cached = {row["input_sha256"]: feature for row, feature in
                  zip(old["rows"], old["features"], strict=True)}
    rows, features = [], []
    for path in paths:
        record = load_archived_observation(path)
        observation = native_observation(record)
        digest = input_sha256(observation)
        feature = cached.get(digest)
        if feature is None:
            feature = torch.as_tensor(encoder.encode(observation), dtype=torch.float32).cpu()
            cached[digest] = feature
        if feature.shape != (encoder.feature_dim,) or not torch.isfinite(feature).all():
            raise ValueError("Invalid native VLM features")
        features.append(feature)
        rows.append(dict(observation_path=str(Path(path).resolve()), input_sha256=digest,
                         native_steps=record["native_steps"]))
    if not rows:
        raise ValueError("No native observations supplied")
    return dict(schema=CACHE_SCHEMA, encoder_manifest=encoder.manifest,
                features=torch.stack(features), rows=rows, normalization="none")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="500m")
    parser.add_argument("--snapshot", type=Path, required=True,
                        help="Existing local snapshot at the documented immutable revision")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--observations", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists; use a new cache filename")
    encoder = NativeFrozenVLMEncoder(args.snapshot, model=args.model, device=args.device)
    result = encode_archives(args.observations, encoder, reuse=args.reuse)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(result, stream)
    print(json.dumps(dict(output=str(args.output), rows=len(result["rows"]),
                          feature_dim=encoder.feature_dim, model=args.model)))


if __name__ == "__main__":
    main()
