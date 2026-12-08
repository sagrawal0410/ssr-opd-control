"""A time-limit continuation cannot silently switch policy or reuse a failure."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
spec = importlib.util.spec_from_file_location(
    "collect_pear_continuation_test",
    Path(__file__).parents[1]/"scripts/collect_pear_trajectories.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, **updates):
    case = dict(name="train5", task_id=1, trial_id=5, student_prefix="source/turn-002",
                source_checkpoint="warm22b.pt")
    original = tmp_path/"original"
    original.mkdir()
    summary = dict(case=case, clean=True, complete=False, success=False,
                   stop_reason="episode_time_limit", student_prefix_macros=2)
    summary.update(updates)
    (original/"summary.json").write_text(json.dumps(summary))
    output = tmp_path/"continued"
    output.with_suffix(".continuation.json").write_text(json.dumps(dict(train5=str(original))))
    return dict(cases=[dict(case)]), output


def test_explicit_same_episode_continuation(tmp_path):
    plan, output = fixture(tmp_path)
    module.apply_continuation_request(plan, output)
    assert plan["cases"][0]["continued_after_wall_limit"]
    assert plan["cases"][0]["reuse_episode"] == str(tmp_path/"original")


@pytest.mark.parametrize("updates", [dict(complete=True), dict(clean=False), dict(success=True)])
def test_never_relabels_completed_or_unclean_attempt(tmp_path, updates):
    plan, output = fixture(tmp_path, **updates)
    with pytest.raises(ValueError, match="clean time-limited"):
        module.apply_continuation_request(plan, output)


def test_rejects_different_student_parent(tmp_path):
    plan, output = fixture(tmp_path)
    plan["cases"][0]["source_checkpoint"] = "different-parent.pt"
    with pytest.raises(ValueError, match="source_checkpoint"):
        module.apply_continuation_request(plan, output)


def test_rejects_changed_fresh_pool(tmp_path):
    plan, output = fixture(tmp_path)
    plan["cases"][0]["fresh_starts"] = "another-task.npy"
    with pytest.raises(ValueError, match="fresh_starts"):
        module.apply_continuation_request(plan, output)


@pytest.mark.parametrize("custom", [False, True])
def test_collector_routes_teacher_and_task_pool(monkeypatch, tmp_path, custom):
    """A teacher ablation must actually call its selected model on its own task pool."""
    captured = {}

    class Env:
        def __init__(self, **kwargs):
            captured["env"] = kwargs

        def reset(self, trial_id):
            captured["trial_id"] = trial_id
            raise RuntimeError("stop before simulation")

        def close(self):
            captured["env_closed"] = True

    class Teacher:
        request_manifest = {}

        def __init__(self, **kwargs):
            captured["teacher"] = kwargs

        def healthcheck(self):
            captured["healthcheck"] = True

        def close(self):
            captured["teacher_closed"] = True

    monkeypatch.setattr(module, "PearLibero", Env)
    monkeypatch.setattr(module, "HistoryTeacher", Teacher)
    plan = dict(pear_root="pear", native_python="sim-python", temperature=.3,
                reasoning_effort="medium", tokenizer_snapshot="tokenizer",
                tokenizer_python="token-python", ledger_turns=12,
                fresh_starts="default-pool.npy", native_step_limit=280)
    case = dict(task_id=2, trial_id=1000)
    if custom:
        plan.update(teacher_model="pear-libero-only", teacher_base_url="http://127.0.0.1:8001/v1")
        case["fresh_starts"] = "object2-pool.npy"
    result = module.run_episode(plan, case, tmp_path, module.time.time() + 30,
                                SimpleNamespace(save=lambda *_: None), None, None)
    assert "stop before simulation" in result["stop_reason"]
    assert captured["teacher"]["model"] == (
        "pear-libero-only" if custom else "pear-27b-nvfp4-550e58fc-low")
    assert captured["teacher"]["base_url"] == (
        "http://127.0.0.1:8001/v1" if custom else "http://127.0.0.1:8000/v1")
    assert captured["env"]["fresh_starts"] == ("object2-pool.npy" if custom else "default-pool.npy")
    assert captured["env"]["native_step_limit"] == 280
    assert captured["trial_id"] == 1000
    assert captured["healthcheck"] and captured["teacher_closed"] and captured["env_closed"]


def test_failed_teacher_preflight_never_constructs_simulator(monkeypatch, tmp_path):
    """A tokenizer/served-model mismatch produces failure evidence before robot setup."""
    closed, saved = [], {}

    class Teacher:
        def healthcheck(self):
            raise ValueError("wrong pinned model")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module, "teacher_from_plan", lambda plan: Teacher())
    monkeypatch.setattr(module, "PearLibero", lambda **kwargs: pytest.fail("No simulator allowed"))
    result = module.run_episode({}, dict(task_id=1, trial_id=1000), tmp_path,
                                module.time.time() + 30,
                                SimpleNamespace(save=lambda path, value:
                                                saved.update({path.name: value})), None, None)
    assert not result["success"] and result["accepted_states"] == 0
    assert result["native_steps"] is None and not result["clean"]
    assert "wrong pinned model" in saved["error.json"]["error"]
    assert saved["summary.json"] == result and closed == [True]


@pytest.mark.parametrize("body", [
    dict(model="wrong-model", choices=[dict(index=0), dict(index=1)]),
    dict(model="selected-model", choices=[dict(index=0), dict(index=0)]),
    dict(model="selected-model", choices=[dict(index=1), dict(index=0)]),
    dict(model="selected-model", choices=[dict(index=0)]),
])
def test_cached_response_identity_is_checked_before_reuse(tmp_path, body):
    context = dict(instruction="lift", images=["left", "right"], state={}, native_steps=0,
                   native_step_limit=280, gripper_command=1)
    request = dict(model="selected-model", n=2)
    source = tmp_path / "source"
    source.mkdir()
    (source / "before.json").write_text(json.dumps(context))
    (source / "request.json").write_text(json.dumps(request))
    (source / "response.bin").write_text(json.dumps(body))
    teacher = SimpleNamespace(model="selected-model", build_payload=lambda *_: request)
    with pytest.raises(ValueError, match="Cached teacher identity or sample count differs"):
        module.reuse_pair(source, teacher, SimpleNamespace(context=context), tmp_path / "unused",
                          None, SimpleNamespace(save=lambda *_: pytest.fail("No reuse allowed")))
