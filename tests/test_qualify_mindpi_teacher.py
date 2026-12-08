"""Native-action boundary checks; these tests never load a teacher or simulator."""
import ast
import importlib.util
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mindpi_qualify", ROOT / "scripts/qualify_mindpi_teacher.py")
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


@pytest.fixture
def stats():
    return dict(min=[-0.9375] * 3 + [-0.375] * 3 + [0],
                max=[0.9375] * 3 + [0.375] * 3 + [1], mask=[True] * 6 + [False])


def test_native_right_arm_and_gripper_boundary(stats):
    raw = np.zeros((16, 14), dtype=np.float32)
    raw[:, :7] = 999  # Left arm must never enter the single-arm environment.
    raw[:, 7:13] = [2, -2, 0, 1, -1, 0.5]
    raw[:4, 13] = [-1, 0, 0.499, 0.5]
    action = q.native_actions(raw, stats)
    np.testing.assert_allclose(action[0, :6], [0.9375, -0.9375, 0, 0.375, -0.375, 0.1875])
    np.testing.assert_array_equal(action[:4, 6], [1, 1, 1, -1])
    np.testing.assert_array_equal(raw[:, 0], 999)  # No mutation of saved raw draws.


def test_matches_actual_pinned_upstream_unnormalizer(stats):
    path = ROOT / "external/vlaflow-mindpi-0343ee3/examples/LIBERO/eval_files/model2libero_interface.py"
    if not path.exists():
        pytest.skip("Read-only pinned upstream checkout is optional in unit-test environments")
    tree = ast.parse(path.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "ModelClient")
    function = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "unnormalize_actions")
    function.decorator_list = []
    namespace = {"np": np, "Dict": Dict}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), "exec"), namespace)
    raw = np.random.default_rng(7).normal(size=(16, 14)).astype(np.float32)
    expected = namespace["unnormalize_actions"](raw[:, 7:14].copy(), stats)
    expected[:, 6] = 1 - 2 * (expected[:, 6] > 0.5)
    np.testing.assert_allclose(q.native_actions(raw, stats), expected, atol=1e-7)


@pytest.mark.parametrize("raw", [np.zeros((16, 7)), np.full((16, 14), np.nan), np.zeros((1, 16, 14))])
def test_rejects_bad_action_shapes_or_nonfinite(raw, stats):
    with pytest.raises(ValueError):
        q.native_actions(raw, stats)


def test_camera_rotation_channel_order_and_exact_area_resize():
    cv2 = pytest.importorskip("cv2")
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[:128, :128] = [255, 0, 0]
    image[:128, 128:] = [0, 255, 0]
    image[128:, :128] = [0, 0, 255]
    image[128:, 128:] = [60, 90, 120]
    a, b = q.preprocess_images([image, image])
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8
    np.testing.assert_array_equal(a[0, 0], [60, 90, 120])
    np.testing.assert_array_equal(a[-1, -1], [255, 0, 0])
    np.testing.assert_array_equal(a, cv2.resize(image[::-1, ::-1], (224, 224), interpolation=cv2.INTER_AREA))
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="exactly"):
        q.preprocess_images([image])


def pool(tmp_path, *, seed=2000):
    path = tmp_path / "starts.npy"
    np.save(path, np.arange(12, dtype=float).reshape(1, 12))
    metadata = dict(suite="libero_object", task_id=1, first_start=1000, count=1,
                    seeds=[seed], checked=True, check={"passed": True}, sha256=q.sha(path))
    path.with_suffix(".json").write_text(json.dumps(metadata))
    return dict(task_id=1, trial_id=1000, scene_seed=seed, fresh_starts=str(path))


def test_exact_archived_pool_row_and_seed(tmp_path):
    case = pool(tmp_path)
    state, meta = q.validate_pool(case)
    np.testing.assert_array_equal(state, np.arange(12))
    with pytest.raises(ValueError, match="generation seed"):
        q.validate_pool(dict(case, scene_seed=2001))
    with pytest.raises(ValueError, match="task/suite"):
        q.validate_pool(dict(case, task_id=2))
    with Path(case["fresh_starts"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        q.validate_pool(case)


def test_preparation_preserves_original_and_changes_only_runtime_paths(tmp_path):
    yaml = pytest.importorskip("yaml")
    original = tmp_path / "snapshots" / q.MODEL_REVISION
    (original / "checkpoints").mkdir(parents=True)
    checkpoint = original / "checkpoints/steps_100000_pytorch_model.pt"
    checkpoint.write_bytes(b"not-loaded-in-this-test")
    config = {"framework": {"name": "MindPI", "qwenvl": {"base_vlm": "old", "attn_implementation": "flash_attention_2"},
                           "action_model": {"future_action_window_size": 15, "action_dim": 14}}, "untouched": [1, 2]}
    original_text = yaml.safe_dump(config)
    (original / "config.full.yaml").write_text(original_text)
    (original / "dataset_statistics.json").write_text('{"franka": {}}')
    backbone = tmp_path / "backbone/snapshots" / q.BACKBONE_REVISION
    backbone.mkdir(parents=True)
    (backbone / "config.json").write_text("{}")
    output = tmp_path / "derived"
    proof = q.prepare_model(checkpoint, backbone, output)
    after = yaml.safe_load((output / "config.full.yaml").read_text())
    config["framework"]["qwenvl"] = {"base_vlm": str(backbone), "attn_implementation": "sdpa"}
    assert after == config
    assert (original / "config.full.yaml").read_text() == original_text
    assert Path(proof["checkpoint"]).is_symlink()


def training_plan():
    return dict(phase="train", cases=[
        dict(task_id=task, trial_id=1000 + row, scene_seed=5000 + row)
        for task in (1, 0, 2) for row in range(2)])


def test_default_qualification_cases_unchanged():
    plan = dict(cases=[dict(task_id=task, trial_id=1000, scene_seed=2000) for task in (1, 0, 2)])
    assert q.validate_plan(plan) == "qualification"
    plan["cases"][0]["scene_seed"] = 5000
    with pytest.raises(ValueError, match="First qualification"):
        q.validate_plan(plan)


def test_explicit_train_six_cases_allowed():
    plan = training_plan()
    assert q.validate_plan(plan) == "train"
    assert len(plan["cases"]) == 6
    plan["cases"].reverse()
    assert q.validate_plan(plan) == "train"
    del plan["phase"]
    with pytest.raises(ValueError, match="First qualification"):
        q.validate_plan(plan)


def test_bounded_object1_training_subset_allowed():
    plan = training_plan()
    plan["cases"] = plan["cases"][:2]
    assert q.validate_plan(plan) == "train"
    plan["cases"] = []
    with pytest.raises(ValueError, match="nonempty subset"):
        q.validate_plan(plan)


@pytest.mark.parametrize("split", ["gate", "report", "qualification"])
@pytest.mark.parametrize("level", ["plan", "case"])
def test_train_rejects_heldout_split_markers(split, level):
    plan = training_plan()
    (plan if level == "plan" else plan["cases"][0])["split"] = split
    with pytest.raises(ValueError, match="non-train splits"):
        q.validate_plan(plan)


@pytest.mark.parametrize("phase", ["gate", "report", "recovery"])
def test_other_collection_phases_not_enabled(phase):
    plan = training_plan()
    plan["phase"] = phase
    with pytest.raises(ValueError, match="Supported phases"):
        q.validate_plan(plan)


def test_train_duplicate_case_rejected():
    plan = training_plan()
    plan["cases"][1] = dict(plan["cases"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        q.validate_plan(plan)


@pytest.mark.parametrize("change", [{"scene_seed": 2000}, {"scene_seed": 30000}, {"trial_id": 1002}, {"task_id": 3}])
def test_train_cases_cannot_expand_or_relabel_heldout_starts(change):
    plan = training_plan()
    plan["cases"][0].update(change)
    with pytest.raises(ValueError, match="subset of Object1/0/2"):
        q.validate_plan(plan)


@pytest.mark.parametrize("field", ["wall_seconds", "episode_wall_seconds"])
@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), 7201])
def test_training_budget_remains_bounded(field, limit):
    plan = training_plan()
    plan[field] = limit
    with pytest.raises(ValueError, match="finite bounded"):
        q.validate_plan(plan)


def test_training_pool_requires_exact_two_seed_rows(tmp_path):
    case = pool(tmp_path, seed=5000)
    with pytest.raises(ValueError, match="two-row pool"):
        q.validate_pool(case, phase="train")
    path = Path(case["fresh_starts"])
    rows = np.arange(24, dtype=float).reshape(2, 12)
    np.save(path, rows)
    meta = json.loads(path.with_suffix(".json").read_text())
    meta.update(count=2, seeds=[5000, 5001], sha256=q.sha(path))
    path.with_suffix(".json").write_text(json.dumps(meta))
    state, _ = q.validate_pool(dict(case, trial_id=1001, scene_seed=5001), phase="train")
    np.testing.assert_array_equal(state, rows[1])


def test_request_ids_use_actual_seed_and_avoid_episode_collisions():
    cases = training_plan()["cases"]
    ids = [q.query_request_id("/runs/train-01", case, 3) for case in cases]
    assert len(set(ids)) == 6
    assert ids[:2] == ["train-01-object1-seed5000-query3", "train-01-object1-seed5001-query3"]
    assert q.query_request_id("/runs/qualification-01", dict(task_id=1, scene_seed=2000), 0) == \
        "qualification-01-object1-seed2000-query0"
