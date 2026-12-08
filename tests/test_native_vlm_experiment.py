"""Archive alignment and before/after bookkeeping; no model or real training jobs."""
import base64
import copy
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "native_fit", ROOT / "scripts/native_vlm_experiment.py")
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def archives(tmp_path):
    from smolvla_libero_baseline import archive_observation

    root = tmp_path / "train"
    episode = root / "object1-seed5000"
    episode.mkdir(parents=True)
    case = dict(task_id=1, trial_id=1000, scene_seed=5000, split="train")
    save(root / "plan.json", dict(phase="train", split="train", cases=[case]))
    save(episode / "result.json", dict(case=case, success=True, status="success", native_steps=20))
    stats = dict(min=[-0.9] * 3 + [-0.3] * 3 + [0.],
                 max=[0.9] * 3 + [0.3] * 3 + [1.], mask=[True] * 6 + [False])
    teacher = dict(model_id=n.MODEL_ID, model_revision=n.MODEL_REVISION,
                   source_revision=n.SOURCE_REVISION, backbone_revision=n.BACKBONE_REVISION,
                   action_space=n.ACTION_SPACE, chunk_steps=16, samples_per_observation=2,
                   statistics=stats)
    save(root / "teacher.json", teacher)
    image = io.BytesIO()
    Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(image, format="PNG")
    encoded = base64.b64encode(image.getvalue()).decode()
    rows, telemetry, traces, cache_rows = [], [], [], []
    for query, step in enumerate((0, 16)):
        state = dict(eef_pos=[0.2 + 0.01 * query, 0., 0.3], eef_quat=[0., 0., 0., 1.],
                     gripper_qpos=[0.03, -0.03])
        raw = dict(images=[encoded, encoded], raw_state=state, native_steps=step,
                   instruction="put cream cheese in basket", reset_stabilization_steps=10,
                   action_space=n.ACTION_SPACE, executed=[])
        if query:
            raw["executed"] = [dict(native_step=step, action=[0.] * 6 + [1.], after_state=state)]
        folder = episode / f"query-{query:03d}"
        archive_observation(folder, raw)
        obs = folder / "observation.json"
        digest = n.input_sha256(n.native_observation(raw))
        draws = []
        for draw in range(2):
            normalized = np.zeros((16, 14), np.float32)
            normalized[:, 7:13] = 0.1 * draw
            normalized[:, 13] = draw
            draws.append(dict(seed=100 + 2 * query + draw,
                              normalized_actions=normalized.tolist(),
                              native_actions=n.native_actions(normalized, stats).tolist()))
        save(folder / "teacher-draws.json", dict(model_revision=n.MODEL_REVISION,
             action_space=n.ACTION_SPACE, executes_draw=0,
             request_id=n.query_request_id(root, case, query), draws=draws))
        executed = 16 if query == 0 else 4
        telemetry.append(dict(query=query, owner="MindPI", executed_draw=0, samples=2,
                              draw_seeds=[d["seed"] for d in draws],
                              native_step_before=step, native_step_after=step + executed))
        traces.append(dict(steps=[dict(native_step=step + i + 1,
                                       action=draws[0]["native_actions"][i])
                                  for i in range(executed)]))
        rows.append(dict(observation_path=str(obs), origin="demo", data_role="train"))
        cache_rows.append(dict(observation_path=str(obs), input_sha256=digest, native_steps=step))
    for filename, content in (("telemetry.jsonl", telemetry), ("native-steps.jsonl", traces)):
        (episode / filename).write_text("\n".join(map(json.dumps, content)) + "\n")
    receipt = root / "receipt.json"
    save(receipt, dict(schema="native-chunk-train-set-v1", split="train",
                       teacher_metadata="teacher.json", rows=rows))
    cache = root / "features.pt"
    torch.save(dict(schema=n.CACHE_SCHEMA, normalization="none", rows=cache_rows[::-1],
                    encoder_manifest=dict(native_input_schema=n.INPUT_SCHEMA, history_mode="none",
                                          feature_dim=3, model_id="test-base", revision="pin"),
                    features=torch.tensor([[4., 5., 6.], [1., 2., 3.]])), cache)
    return root, episode, cache, receipt


def test_loader_joins_reordered_features_and_retains_full_terminal_forecast(archives):
    _, _, cache, receipt = archives
    data = n.load_training_set(cache, receipt)
    torch.testing.assert_close(data["features"], torch.tensor([[1., 2., 3.], [4., 5., 6.]]))
    assert data["labels"].shape == (2, 2, 16, 7)
    assert [r["executed_steps"] for r in data["rows"]] == [16, 4]
    assert data["labels"][1, 0, 15, 6] == 1  # Label exists even though only four actions executed.
    assert data["labels"][1, 1, 15, 6] == -1


@pytest.mark.parametrize("fault", ["qualification", "failed_demo", "changed_input", "swap_draws"])
def test_loader_rejects_leaks_failure_and_misaligned_pairs(archives, fault):
    root, episode, cache, receipt = archives
    if fault == "qualification":
        save(root / "plan.json", dict(phase="qualification"))
    elif fault == "failed_demo":
        result = n.read(episode / "result.json")
        result.update(success=False, status="native_horizon")
        save(episode / "result.json", result)
    elif fault == "changed_input":
        path = episode / "query-000/observation.json"
        record = n.read(path)
        record["instruction"] += " changed"
        save(path, record)
    else:
        path = episode / "query-000/teacher-draws.json"
        reply = n.read(path)
        reply["draws"].reverse()
        save(path, reply)
    with pytest.raises(ValueError):
        n.load_training_set(cache, receipt)


def test_query_only_corrections_preserve_student_execution_separately(archives):
    _, episode, cache, receipt = archives
    document = n.read(receipt)
    document["rows"] = document["rows"][:1]
    document["rows"][0]["origin"] = "correction"
    save(receipt, document)
    result = n.read(episode / "result.json")
    result.update(success=False, status="native_horizon", checkpoint_sha256="a" * 64)
    save(episode / "result.json", result)
    record = n.load_archived_observation(episode / "query-000/observation.json")
    student = dict(checkpoint_sha256="a" * 64, owner="student", native_step_before=0,
                   executed_steps=16, query=0, native_actions=[[-0.1] * 6 + [-1.]] * 16,
                   source_input_sha256=n.input_sha256(n.native_observation(record)))
    save(episode / "query-000/student-action.json", student)
    # A relabeled demo receipt is insufficient: it must match actual student controls.
    with pytest.raises(ValueError, match="verified student"):
        n.load_training_set(cache, receipt)
    (episode / "telemetry.jsonl").write_text(json.dumps(student) + "\n")
    trace = dict(steps=[dict(native_step=i + 1, action=student["native_actions"][i])
                       for i in range(16)])
    (episode / "native-steps.jsonl").write_text(json.dumps(trace) + "\n")
    data = n.load_training_set(cache, receipt)
    assert data["rows"][0]["executed_steps"] == 16
    assert data["rows"][0]["teacher_draw0_executed_steps"] == 0
    labels = episode / "query-000/teacher-draws.json"
    bad = n.read(labels)
    bad["request_id"] = "other-state"
    save(labels, bad)
    with pytest.raises(ValueError, match="request ID"):
        n.load_training_set(cache, receipt)


def test_calibration_is_fixed_and_rejects_encoder_change(archives, tmp_path):
    _, _, cache, receipt = archives
    data = n.load_training_set(cache, receipt)
    target = tmp_path / "calibration.pt"
    n.make_calibration(data, target)
    fixed = n.load_calibration(target, data)
    torch.testing.assert_close(fixed["mean"], data["features"].mean(0))
    with pytest.raises(FileExistsError):
        n.make_calibration(data, target)
    changed = copy.deepcopy(data)
    changed["encoder_manifest"]["revision"] = "other"
    with pytest.raises(ValueError, match="calibration"):
        n.load_calibration(target, changed)


def test_before_checkpoint_matches_fit_initialization_without_running_training(archives, tmp_path,
                                                                              monkeypatch):
    from ssr_opd.native_chunk import load_native_checkpoint

    _, _, cache, receipt = archives
    data = n.load_training_set(cache, receipt)
    fixed = n.fit_feature_calibration(data["features"])
    output = tmp_path / "fit"

    def no_training(features, labels, **kwargs):
        before, payload = load_native_checkpoint(output / "mse-before.pt")
        initial = n.initialize(data, fixed, kwargs["objective"], kwargs["seed"])
        for key, tensor in initial.state_dict().items():
            torch.testing.assert_close(tensor, before.state_dict()[key], rtol=0, atol=0)
        assert payload["training"]["updates"] == 0
        assert kwargs["executed_steps"] == [16, 4]
        return initial, {"updates": 0, "test_no_training": True}

    monkeypatch.setattr(n, "train_native_head", no_training)
    report = n.fit(data, fixed, output, objective="mse", seed=27)
    assert (output / "mse-after.pt").exists()
    assert report["mse"]["before"] == report["mse"]["after"]
    assert "not task success" in report["mse"]["before"]["kind"]
    with pytest.raises(ValueError, match="1..2000"):
        n.fit(data, fixed, tmp_path / "unbounded", updates=2001)
