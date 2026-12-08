"""Pinned, offline Qwen3-VL-Instruct prompt counting, with no model weights.

Unlike PEAR's counter, this uses the chosen checkpoint's native processor and
image expansion. Snapshot assets are bound on construction and checked before
and after every count. The serving process must use the same revision and
processor defaults; this is a request budget check, not a server attestation.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

PINNED_MODELS = {
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "Qwen/Qwen3-VL-32B-Instruct": "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _assets(snapshot):
    # Bind all configuration/tokenizer/template sidecars, including files absent
    # from PEAR. Weight files are neither read nor needed by AutoProcessor.
    files = sorted(path for path in snapshot.rglob("*") if path.is_file()
                   and path.suffix in {".json", ".jinja", ".txt", ".model"})
    assets = {str(path.relative_to(snapshot)): _digest(path.read_bytes()) for path in files}
    required = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    if not required.issubset(assets):
        raise ValueError("Qwen snapshot lacks tokenizer/config assets")
    config = json.loads((snapshot / "config.json").read_text())
    if config.get("model_type") != "qwen3_vl":
        raise ValueError("Expected the pinned Qwen3-VL architecture")
    if not any(name in assets for name in ("preprocessor_config.json", "processor_config.json")):
        raise ValueError("Qwen snapshot lacks its native image processor configuration")
    return assets


def _decode_images(payload, image_limit):
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Token counter requires chat messages")
    images, hashes = [], []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Invalid chat message")
        if any(message.get(name) not in (None, "") for name in ("reasoning", "reasoning_content")):
            raise ValueError("Qwen Instruct cannot carry PEAR reasoning history")
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError("Only text/image messages are supported")
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" \
                    and isinstance(block.get("text"), str):
                continue
            if not isinstance(block, dict) or set(block) != {"type", "image_url"} \
                    or block["type"] != "image_url":
                raise ValueError("Only original PNG image_url blocks are supported")
            descriptor = block["image_url"]
            prefix = "data:image/png;base64,"
            if (not isinstance(descriptor, dict) or set(descriptor) != {"url"}
                    or not isinstance(descriptor["url"], str)
                    or not descriptor["url"].startswith(prefix)):
                raise ValueError("Expected inline original PNG images")
            raw = base64.b64decode(descriptor["url"][len(prefix):], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                if (image.format != "PNG" or image.size != (512, 512) or image.mode != "RGB"
                        or getattr(image, "n_frames", 1) != 1):
                    raise ValueError("Expected single-frame 512x512 RGB PNG images")
                image.load()
                images.append(image.copy())
            hashes.append(_digest(raw))
    if not images or len(images) % 2 or len(images) > image_limit:
        raise ValueError("Expected complete camera pairs within the declared image limit")
    return images, hashes


def _validate_payload_options(payload):
    if any(name in payload for name in (
        "chat_template_kwargs", "thinking_token_budget", "reasoning_effort",
        "mm_processor_kwargs", "tools", "tool_choice",
    )):
        raise ValueError("Qwen Instruct budget only supports native non-thinking text/image chat")


def _count_payload(snapshot, payload, *, image_limit, transformers_version):
    import torch
    import transformers
    from transformers import AutoProcessor

    if transformers.__version__ != transformers_version:
        raise ValueError("Qwen token counter Transformers runtime differs from its manifest")
    torch.set_num_threads(2)
    _validate_payload_options(payload)
    assets = _assets(snapshot)
    images, hashes = _decode_images(payload, image_limit)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                              trust_remote_code=False)
    messages = copy.deepcopy(payload["messages"])
    image_index = 0
    for message in messages:
        if isinstance(message["content"], list):
            for block in message["content"]:
                if block["type"] == "image_url":
                    block.clear()
                    block.update(type="image", image=images[image_index])
                    image_index += 1
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Deliberately no PEAR-specific max_pixels or fixed image-grid assertion.
    encoded = processor(text=[rendered], images=images, return_tensors="pt",
                        truncation=False, padding=False)
    if any(value.device.type != "cpu" for value in encoded.values() if torch.is_tensor(value)):
        raise ValueError("Prompt counting must remain on CPU")
    if encoded["input_ids"].ndim != 2 or encoded["input_ids"].shape[0] != 1:
        raise ValueError("Expected one untruncated prompt")
    if _assets(snapshot) != assets:
        raise ValueError("Qwen processor assets changed while counting")
    return dict(prompt_tokens=int(encoded["input_ids"].shape[-1]), image_count=len(images),
                image_grid_thw=encoded["image_grid_thw"].tolist(), images_sha256=hashes,
                request_sha256=_digest(_json_bytes(payload)),
                rendered_prompt_sha256=_digest(rendered.encode()), assets_sha256=assets,
                transformers_version=transformers.__version__,
                counter_source_sha256=_digest(Path(__file__).read_bytes()),
                generation_requests=0, loaded_model_weights=False, device="cpu")


def worker_command(python_executable, snapshot, *, image_limit, transformers_version):
    # -I keeps adjacent ssr_opd/types.py from shadowing stdlib types on startup.
    return [str(python_executable), "-I", "-B", str(Path(__file__).resolve()),
            "--worker", str(snapshot), str(image_limit), transformers_version]


class QwenPromptBudget:
    def __init__(self, snapshot_path, max_model_len, *, model_id, python_executable=None,
                 transformers_version="5.10.4", image_limit=4):
        if model_id not in PINNED_MODELS:
            raise ValueError("Unsupported Qwen Instruct model")
        self.snapshot = Path(snapshot_path).expanduser().resolve()
        if self.snapshot.name != PINNED_MODELS[model_id] or not self.snapshot.is_dir():
            raise ValueError("Qwen tokenizer must use the exact pinned snapshot revision")
        if type(max_model_len) is not int or max_model_len < 1:
            raise ValueError("Context limit must be an explicit positive integer")
        if type(image_limit) is not int or not 2 <= image_limit <= 64 or image_limit % 2:
            raise ValueError("Image limit must be an even integer from 2 to 64")
        if not isinstance(transformers_version, str) or not transformers_version.strip():
            raise ValueError("An exact Transformers version is required")
        self.python = Path(python_executable or sys.executable).expanduser().absolute()
        if not self.python.is_file() or not os.access(self.python, os.X_OK):
            raise ValueError("Tokenizer Python must be a local executable")
        self.max_model_len, self.image_limit = max_model_len, image_limit
        self._manifest = dict(
            kind="qwen3-vl-offline-token-budget-v1", model_id=model_id,
            revision=PINNED_MODELS[model_id], snapshot=str(self.snapshot),
            assets_sha256=_assets(self.snapshot), transformers_version=transformers_version,
            counter_source_sha256=_digest(Path(__file__).read_bytes()),
            python_executable=str(self.python), max_model_len=max_model_len,
            image_limit=image_limit, image_size=[512, 512], image_color_mode="RGB",
            image_processing="pinned_native_processor_defaults", truncation=False,
            padding=False, local_files_only=True,
        )

    @property
    def manifest(self):
        return copy.deepcopy(self._manifest)

    def _check_assets(self):
        if (_assets(self.snapshot) != self._manifest["assets_sha256"]
                or _digest(Path(__file__).read_bytes()) != self._manifest["counter_source_sha256"]):
            raise ValueError("Qwen token-counter assets or source changed")

    def validate(self, payload):
        payload = copy.deepcopy(payload)
        _validate_payload_options(payload)
        images, hashes = _decode_images(payload, self.image_limit)
        maximum = payload.get("max_tokens")
        if type(maximum) is not int or not 0 < maximum < self.max_model_len:
            raise ValueError("Output budget leaves no space for its prompt")
        self._check_assets()
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        result = json.loads(subprocess.run(
            worker_command(self.python, self.snapshot, image_limit=self.image_limit,
                           transformers_version=self._manifest["transformers_version"]),
            input=_json_bytes(payload), env=environment, capture_output=True,
            timeout=120, check=True,
        ).stdout)
        expected = dict(image_count=len(images), images_sha256=hashes,
                        request_sha256=_digest(_json_bytes(payload)),
                        assets_sha256=self._manifest["assets_sha256"],
                        transformers_version=self._manifest["transformers_version"],
                        counter_source_sha256=self._manifest["counter_source_sha256"],
                        generation_requests=0, loaded_model_weights=False, device="cpu")
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError("Qwen token count is not bound to this request and processor")
        grids = result.get("image_grid_thw")
        if (not isinstance(grids, list) or len(grids) != len(images)
                or any(not isinstance(grid, list) or len(grid) != 3
                       or any(type(n) is not int or n < 1 for n in grid) for grid in grids)):
            raise ValueError("Qwen processor returned invalid image grids")
        count = result.get("prompt_tokens")
        if type(count) is not int or count < 1:
            raise ValueError("Invalid prompt token count")
        if count + maximum > self.max_model_len:
            raise ValueError("Prompt plus output exceeds the declared context limit")
        self._check_assets()
        return dict(result, max_tokens=maximum, total_token_budget=count + maximum,
                    remaining_context_margin=self.max_model_len - count - maximum,
                    counter_manifest=self.manifest)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--worker":
        raise SystemExit("Use QwenPromptBudget with the dedicated teacher Python")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        raise SystemExit("Offline CPU-only worker environment is required")
    print(json.dumps(_count_payload(Path(sys.argv[2]), json.loads(sys.stdin.buffer.read()),
                                    image_limit=int(sys.argv[3]), transformers_version=sys.argv[4]),
                     allow_nan=False))
