#!/usr/bin/env python3
"""Bounded MindPI native LIBERO qualification or TRAIN collection; no student training.

Modes: prepare-model copies only config/statistics and links downloaded weights;
serve loads the model in its isolated interpreter; run uses a separate simulator
interpreter and HTTP /act. The server draws K=2 independent flow chunks from the
same observation. Only draw zero executes, for up to 16 native steps per query.
Plans default to qualification on seed2000. Explicit phase="train" collects a
bounded subset of Object1/0/2 seeds5000/5001, using checked two-row TRAIN pools.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import urllib.error
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "0343ee3dcb360bef45bd6650480548bb029eface"
MODEL_REVISION = "e139df5c149e353cc0a16b9cb6ea3f35d74a156f"
BACKBONE_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
MODEL_ID = "EmberNoWeither/MindPI_OXEMix_LIBERO_Finetuned"
ACTION_SPACE = "native_LIBERO_relative_OSC_POSE"
CHUNK = 16
HORIZON = 280


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def check_source(path):
    revision = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
        text=True).strip()
    if revision != SOURCE_REVISION or dirty:
        raise ValueError("MindPI requires the clean pinned VLAFlow checkout")


def prepare_model(checkpoint, backbone, output):
    """Create an isolated loader layout. Never change the downloaded originals."""
    import yaml

    checkpoint, backbone, output = map(Path, (checkpoint, backbone, output))
    if MODEL_REVISION not in checkpoint.absolute().parts:
        raise ValueError("Checkpoint must name the pinned Hugging Face snapshot")
    if BACKBONE_REVISION not in backbone.absolute().parts:
        raise ValueError("Backbone must name the pinned Hugging Face snapshot")
    if not checkpoint.is_file() or not (backbone / "config.json").is_file():
        raise FileNotFoundError("Download both checkpoints before preparation")
    original = checkpoint.parent.parent
    config_path = original / "config.full.yaml"
    if not config_path.exists():
        config_path = original / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    if config["framework"]["name"] != "MindPI":
        raise ValueError("This runner only supports MindPI")
    config["framework"]["qwenvl"]["base_vlm"] = str(backbone.absolute())
    config["framework"]["qwenvl"]["attn_implementation"] = "sdpa"
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoints").mkdir()
    derived = output / "checkpoints" / checkpoint.name
    derived.symlink_to(checkpoint.absolute())
    for name in ("config.full.yaml", "config.yaml"):
        (output / name).write_text(yaml.safe_dump(config, sort_keys=False))
    stats_path = output / "dataset_statistics.json"
    stats_path.write_bytes((original / "dataset_statistics.json").read_bytes())
    proof = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                 backbone_revision=BACKBONE_REVISION, checkpoint=str(derived.absolute()),
                 original_checkpoint=str(checkpoint.absolute()), checkpoint_bytes=checkpoint.stat().st_size,
                 original_config_sha256=sha(config_path), derived_config_sha256=sha(output / "config.full.yaml"),
                 statistics_sha256=sha(stats_path), backbone=str(backbone.absolute()),
                 overrides={"framework.qwenvl.base_vlm": str(backbone.absolute()),
                            "framework.qwenvl.attn_implementation": "sdpa"})
    save(output / "preparation.json", proof)
    return proof


def preprocess_images(raw_images):
    """Exact official LIBERO client: rotate 180°, OpenCV INTER_AREA 224²; no crop."""
    import cv2
    import numpy as np

    if len(raw_images) != 2:
        raise ValueError("MindPI requires exactly agentview and wrist RGB")
    processed = []
    for raw in raw_images:
        image = np.asarray(raw)
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("Expected raw simulator 256x256 uint8 RGB")
        processed.append(cv2.resize(np.ascontiguousarray(image[::-1, ::-1]),
                                    (224, 224), interpolation=cv2.INTER_AREA))
    return processed


def native_actions(raw14, stats):
    """Official ModelClient unnormalization plus eval_libero gripper conversion."""
    import numpy as np

    raw = np.asarray(raw14, dtype=np.float32)
    if raw.shape != (CHUNK, 14) or not np.isfinite(raw).all():
        raise ValueError("Expected finite [16,14] normalized flow actions")
    low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
    mask = np.asarray(stats.get("mask", np.ones(7, dtype=bool)), dtype=bool)
    if low.shape != (7,) or high.shape != (7,) or mask.shape != (7,):
        raise ValueError("Expected seven-dimensional native action statistics")
    if not np.isfinite(low).all() or not np.isfinite(high).all() or (high < low).any():
        raise ValueError("Invalid action normalization bounds")
    if mask[6]:
        raise ValueError("Released LIBERO gripper must retain its unnormalized binary mask")
    action = np.clip(raw[:, 7:14].copy(), -1, 1)
    # This upstream threshold is 0.5, NOT zero, even before min/max unnormalization.
    action[:, 6] = np.where(action[:, 6] < 0.5, 0.0, 1.0)
    action = np.where(mask, 0.5 * (action + 1) * (high - low) + low, action)
    action[:, 6] = 1.0 - 2.0 * (action[:, 6] > 0.5)
    return action.astype(np.float32)


def validate_pool(case, phase=None):
    """Select the exact archived row, checking metadata, seed, hash and finiteness."""
    import numpy as np

    path = Path(case["fresh_starts"])
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("suite") != "libero_object" or meta.get("task_id") != case["task_id"]:
        raise ValueError("Fresh pool task/suite mismatch")
    if meta.get("first_start") != 1000 or not meta.get("checked") or not meta.get("check", {}).get("passed"):
        raise ValueError("Fresh pool did not pass the native simulator check")
    if sha(path) != meta.get("sha256"):
        raise ValueError("Fresh pool SHA256 mismatch")
    states = np.load(path, allow_pickle=False)
    row = case["trial_id"] - 1000
    if states.ndim != 2 or len(states) != meta.get("count") or not np.isfinite(states).all():
        raise ValueError("Invalid fresh state array")
    if not 0 <= row < len(states) or meta["seeds"][row] != case["scene_seed"]:
        raise ValueError("Requested start does not match the archived generation seed")
    if phase == "train" and (meta["count"] != 2 or meta["seeds"] != [5000, 5001]):
        raise ValueError("TRAIN collection requires a two-row pool with seeds5000/5001")
    return states[row].copy(), meta


def validate_plan(plan):
    """Keep qualification fixed; permit a nonempty subset of the declared six TRAIN cases."""
    phase = plan.get("phase", "qualification")
    if phase not in ("qualification", "train"):
        raise ValueError("Supported phases are qualification and train; gate/report/recovery are excluded")
    cases = plan["cases"]
    identities = [(c["task_id"], c["trial_id"], c["scene_seed"]) for c in cases]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate cases are not allowed")
    if phase == "qualification":
        if identities != [(1, 1000, 2000), (0, 1000, 2000), (2, 1000, 2000)]:
            raise ValueError("First qualification is Object1/0/2 on the same archived seed2000 starts")
    else:
        if plan.get("split", "train") != "train" or any(c.get("split", "train") != "train" for c in cases):
            raise ValueError("TRAIN collection cannot use gate/report or other non-train splits")
        expected = {(task, 1000 + row, 5000 + row) for task in (1, 0, 2) for row in range(2)}
        if not identities or not set(identities) <= expected:
            raise ValueError("TRAIN collection is a nonempty subset of Object1/0/2 seeds5000/5001 (rows1000/1001)")
    for name, default in (("wall_seconds", 1800), ("episode_wall_seconds", 600)):
        if not 0 < float(plan.get(name, default)) <= 7200:
            raise ValueError(f"Require finite bounded {name} in (0,7200] seconds")
    return phase


def query_request_id(output, case, query):
    return f"{Path(output).name}-object{case['task_id']}-seed{case['scene_seed']}-query{query}"


def decode_images(encoded):
    import numpy as np
    from PIL import Image

    return [np.asarray(Image.open(io.BytesIO(base64.b64decode(x, validate=True))).convert("RGB"))
            for x in encoded]


def load_model(source_root, checkpoint, unnorm_key):
    import torch

    check_source(source_root)
    sys.path.insert(0, str(Path(source_root).absolute()))
    # Direct MindPI construction avoids importing unrelated V-JEPA/training frameworks.
    from vlaflow.model.framework.VLM4A.MindPI import Mind_PI
    from vlaflow.model.framework.share_tools import dict_to_namespace, read_mode_config

    checkpoint = Path(checkpoint)
    proof = json.loads((checkpoint.parent.parent / "preparation.json").read_text())
    if proof["model_revision"] != MODEL_REVISION or proof["backbone_revision"] != BACKBONE_REVISION:
        raise ValueError("Unexpected checkpoint preparation")
    if sha(checkpoint.parent.parent / "config.full.yaml") != proof["derived_config_sha256"]:
        raise ValueError("Derived model config changed after preparation")
    if sha(checkpoint.parent.parent / "dataset_statistics.json") != proof["statistics_sha256"]:
        raise ValueError("Model normalization statistics changed")
    config, norm_stats = read_mode_config(checkpoint)
    config = dict_to_namespace(config)
    if config.framework.name != "MindPI" or config.framework.get("use_state", False):
        raise ValueError("Qualification requires the released image/language-only MindPI")
    if config.framework.action_model.future_action_window_size + 1 != CHUNK:
        raise ValueError("Released MindPI must predict 16-step chunks")
    config.trainer.pretrained_checkpoint = None
    model = Mind_PI(config)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights, strict=True)
    del weights
    model.norm_stats = norm_stats
    model = model.to("cuda").eval()
    # Upstream flow sampling uses FP32 noise with disabled FP32 CUDA autocast.
    # Preserve its native FP32 expert instead of whole-model BF16 conversion.
    model.action_model.float()
    stats = norm_stats[unnorm_key]["action"]
    metadata = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                    backbone_revision=BACKBONE_REVISION, source_revision=SOURCE_REVISION,
                    checkpoint=str(checkpoint), unnorm_key=unnorm_key,
                    action_head_dtype=str(next(model.action_model.parameters()).dtype),
                    backbone_dtype=str(next(model.qwen_vl_interface.model.parameters()).dtype),
                    action_space=ACTION_SPACE, chunk_steps=CHUNK, samples_per_observation=2,
                    statistics=stats, preparation=proof)
    return model, stats, metadata


def serve(args):
    import numpy as np
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    deadline = time.time() + args.wall_seconds
    model, stats, metadata = load_model(args.source_root, args.checkpoint, args.unnorm_key)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "model.json", metadata)
    torch.cuda.reset_peak_memory_stats()
    served_ids = set()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self.respond(404, {"error": "unknown endpoint"})
            self.respond(200, dict(metadata, deadline_epoch=deadline))

        def do_POST(self):
            try:
                if self.path != "/act" or time.time() >= deadline:
                    raise TimeoutError("Endpoint unavailable or model lease expired")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000:
                    raise ValueError("Request body exceeds limit")
                request = json.loads(self.rfile.read(length))
                request_id = str(request["request_id"])
                if request_id in served_ids:
                    raise ValueError("Duplicate request ID; no implicit resampling retries")
                served_ids.add(request_id)
                seeds = request["draw_seeds"]
                if len(seeds) != 2 or len(set(seeds)) != 2 or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
                    raise ValueError("Two distinct explicit integer flow seeds are required")
                images = preprocess_images(decode_images(request["images"]))
                example = {"image": images, "lang": str(request["instruction"])}
                draws = []
                for seed in seeds:
                    if time.time() >= deadline:
                        raise TimeoutError("Model lease expired between independent draws")
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    with torch.inference_mode():
                        result = model.predict_action(examples=[example])
                    torch.cuda.synchronize()
                    raw = np.asarray(result["normalized_actions"])
                    if raw.shape != (1, CHUNK, 14):
                        raise ValueError(f"Unexpected flow output shape {raw.shape}")
                    native = native_actions(raw[0], stats)
                    draws.append(dict(seed=seed, normalized_actions=raw[0].tolist(),
                                      native_actions=native.tolist(),
                                      latency_seconds=time.monotonic() - start))
                response = dict(request_id=request_id, draws=draws, executes_draw=0,
                                action_space=ACTION_SPACE, model_revision=MODEL_REVISION,
                                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                                mean_native_pair_l2=float(np.linalg.norm(
                                    np.asarray(draws[0]["native_actions"]) -
                                    np.asarray(draws[1]["native_actions"]), axis=1).mean()))
                append(output / "draws.jsonl", response)
                self.respond(200, response)
            except Exception as exc:
                traceback.print_exc()
                self.respond(500, {"error": type(exc).__name__, "message": str(exc)})

    server = HTTPServer((args.host, args.port), Handler)
    server.timeout = 1
    save(output / "ready.json", dict(metadata, deadline_epoch=deadline, pid=os.getpid()))
    try:
        while time.time() < deadline:
            server.handle_request()
    finally:
        server.server_close()


class Simulation:
    def __init__(self, case, output):
        import imageio.v2 as imageio
        from ssr_opd.robot_sim import environment_class, use_fresh_starts

        _, self.pool = validate_pool(case)
        use_fresh_starts(case["fresh_starts"])
        self.env = environment_class()("libero_object", case["task_id"], case["trial_id"])
        self.env.FRAME_SIZE = 256
        self.writer = None
        self.steps = 0
        self.success = False
        self.done = False
        self.case = case
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        try:
            if self.env.STABILIZATION_STEP_N != 10:
                raise ValueError("Expected the existing ten-step reset settling convention")
            self.observation = self.env._open_scene()
            self.instruction = str(self.env._benchmark().get_task(case["task_id"]).language)
            self.writer = imageio.get_writer(str(self.output / "rollout.mp4"), fps=20,
                                             codec="libx264", quality=7)
            self.frame()
        except BaseException:
            self.close()
            raise

    def frame(self):
        import numpy as np
        self.writer.append_data(np.concatenate([
            self.observation[k][::-1, ::-1] for k in ("agentview_image", "robot0_eye_in_hand_image")], axis=1))

    def result(self, trace=None):
        from smolvla_native_worker import encode_png, raw_images, raw_state
        images = [base64.b64encode(encode_png(x)).decode() for x in raw_images(self.observation)]
        return dict(images=images, raw_state=raw_state(self.observation), instruction=self.instruction,
                    native_steps=self.steps, native_step_limit=HORIZON, success=self.success,
                    done=self.done, action_space=ACTION_SPACE, executed=trace or [],
                    pool_sha256=self.pool["sha256"], reset_stabilization_steps=10)

    def step(self, actions):
        import numpy as np
        from smolvla_native_worker import raw_state

        values = np.asarray(actions, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 7 or not 1 <= len(values) <= CHUNK or not np.isfinite(values).all():
            raise ValueError("Expected one to sixteen finite native 7D actions")
        if self.done:
            raise RuntimeError("Cannot step a terminated native episode")
        trace = []
        for action in values:
            if self.steps >= HORIZON:
                break
            before = raw_state(self.observation)
            self.observation, reward, scene_done, _ = self.env.scene.step(action.tolist())
            self.steps += 1
            self.success = bool(self.env.scene.check_success())
            self.done = bool(self.success or scene_done or self.steps >= HORIZON)
            self.frame()
            trace.append(dict(native_step=self.steps, action=action.tolist(), before_state=before,
                              after_state=raw_state(self.observation), success=self.success,
                              scene_done=bool(scene_done), reward=float(reward)))
            if self.done:
                break
        append(self.output / "native-steps.jsonl", dict(steps=trace))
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
                request = json.loads(line)
                with redirect_stdout(sys.stderr):
                    command = request["command"]
                    if command == "reset":
                        if env is not None:
                            env.close()
                        env = Simulation(request["case"], request["output"])
                        reply = env.result()
                    elif command == "step" and env is not None:
                        reply = env.step(request["actions"])
                    elif command == "close":
                        if env is not None:
                            env.close()
                            env = None
                        reply = {"closed": True}
                    else:
                        raise ValueError("Reset before stepping; unknown command")
                wire.write(json.dumps(reply, allow_nan=False) + "\n")
                wire.flush()
                if command == "close":
                    break
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                wire.write(json.dumps({"error": type(exc).__name__, "message": str(exc)}) + "\n")
                wire.flush()
    finally:
        if env is not None:
            env.close()


def http_json(url, timeout, body=None):
    if timeout <= 0:
        raise TimeoutError("Qualification wall limit reached")
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read(8192).decode("utf-8", errors="replace")
        raise RuntimeError(f"Teacher HTTP {exc.code}: {detail}") from exc
    if "error" in result:
        raise RuntimeError(result)
    return result


def run(args):
    from smolvla_libero_baseline import NativeClient, archive_observation, simulator_environment

    plan = json.loads(Path(args.plan).read_text())
    phase = validate_plan(plan)
    cases = plan["cases"]
    for case in cases:
        validate_pool(case, phase=phase)
    output = Path(args.output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", plan)
    deadline = time.time() + float(plan.get("wall_seconds", 1800))
    url = plan["model_url"].rstrip("/")
    health = http_json(url + "/health", min(30, deadline - time.time()))
    if health["model_revision"] != MODEL_REVISION or health["source_revision"] != SOURCE_REVISION:
        raise ValueError("Wrong native teacher endpoint")
    deadline = min(deadline, health["deadline_epoch"])
    save(output / "teacher.json", health)

    class Client(NativeClient):
        def __init__(self, folder, episode_deadline):
            self.deadline = episode_deadline
            self.log = (folder / "simulator.log").open("wb")
            env_plan = dict(plan, repository_root=str(ROOT))
            environment = simulator_environment(env_plan)
            Path(environment["XDG_RUNTIME_DIR"]).mkdir(mode=0o700, parents=True, exist_ok=True)
            self.process = subprocess.Popen([plan["native_python"], str(Path(__file__).absolute()), "sim-worker"],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                            env=environment)
            self.buffer = b""

    results = []
    for episode_index, case in enumerate(cases):
        folder = output / f"object{case['task_id']}-seed{case['scene_seed']}"
        folder.mkdir()
        result = dict(case=case, success=False, status="not_started", native_steps=0,
                      teacher_queries=0, accepted_teacher_pairs=0)
        client = None
        try:
            episode_deadline = min(deadline, time.time() + float(plan.get("episode_wall_seconds", 600)))
            if time.time() >= episode_deadline:
                raise TimeoutError("Qualification wall budget exhausted")
            client = Client(folder, episode_deadline)
            obs = client.call(dict(command="reset", case=case, output=str(folder)))
            query = 0
            while not obs["done"]:
                directory = folder / f"query-{query:03d}"
                archive_observation(directory, obs)
                request_id = query_request_id(output, case, query)
                seed = int(plan.get("sampling_seed", 730000)) + episode_index * 1000 + query * 2
                request = dict(request_id=request_id, instruction=obs["instruction"], images=obs["images"],
                               draw_seeds=[seed, seed + 1])
                start = time.monotonic()
                result["teacher_queries"] += 1
                reply = http_json(url + "/act", min(180, episode_deadline - time.time()), request)
                teacher_seconds = time.monotonic() - start
                save(directory / "teacher-draws.json", reply)
                if reply["request_id"] != request_id or reply["action_space"] != ACTION_SPACE or len(reply["draws"]) != 2:
                    raise ValueError("Teacher response differs from the requested native K2 protocol")
                if [draw["seed"] for draw in reply["draws"]] != request["draw_seeds"]:
                    raise ValueError("Teacher draw seeds do not match")
                actions = reply["draws"][0]["native_actions"][:HORIZON - obs["native_steps"]]
                before_step = obs["native_steps"]
                obs = client.call(dict(command="step", actions=actions))
                query += 1
                result.update(native_steps=obs["native_steps"], accepted_teacher_pairs=query,
                              success=bool(obs["success"]))
                append(folder / "telemetry.jsonl", dict(query=query - 1, native_step_before=before_step,
                       native_step_after=obs["native_steps"], success=obs["success"], owner="MindPI",
                       executed_draw=0, samples=2, draw_seeds=request["draw_seeds"],
                       teacher_pair_seconds=teacher_seconds,
                       mean_native_pair_l2=reply["mean_native_pair_l2"]))
                save(folder / "progress.json", result)
            archive_observation(folder / "final-observation", obs)
            result["status"] = "success" if obs["success"] else "native_horizon" if obs["native_steps"] == HORIZON else "scene_done"
        except Exception as exc:
            result.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception as exc:
                    result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            save(folder / "result.json", result)
            results.append(result)
            save(output / "summary.json", dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                 phase=phase,
                 action_space=ACTION_SPACE, horizon=HORIZON, samples_per_observation=2,
                 executes_draw=0, episodes=results, successes=sum(x["success"] for x in results),
                 requested_episodes=len(cases), completed_episodes=sum(x["status"] != "incomplete" for x in results),
                 teacher_training_updates=0, student_training_updates=0))
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prepare = sub.add_parser("prepare-model")
    for key in ("checkpoint", "backbone", "output"):
        prepare.add_argument("--" + key, required=True)
    server = sub.add_parser("serve")
    for key in ("source-root", "checkpoint", "output"):
        server.add_argument("--" + key, required=True)
    server.add_argument("--unnorm-key", default="franka")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8012)
    server.add_argument("--wall-seconds", type=int, default=3600)
    runner = sub.add_parser("run")
    runner.add_argument("--plan", required=True)
    runner.add_argument("--output", required=True)
    sub.add_parser("sim-worker")
    args = parser.parse_args()
    if args.mode == "prepare-model":
        print(json.dumps(prepare_model(args.checkpoint, args.backbone, args.output), indent=2))
    elif args.mode == "sim-worker":
        sim_worker()
    else:
        # Bound model loading/CUDA stalls and simulator cleanup from outside requests.
        wall = args.wall_seconds if args.mode == "serve" else float(json.loads(Path(args.plan).read_text()).get("wall_seconds", 1800)) + 30
        if not 0 < wall <= 7230:
            parser.error("Wall budget must be in (0,7200] seconds")
        def expired(signum, frame):
            raise TimeoutError("Hard wall deadline reached")
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, wall)
        try:
            (serve if args.mode == "serve" else run)(args)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
