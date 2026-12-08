"""No GPU/simulator/teacher calls: exercise execution protocol and replay checks."""
import base64
import copy
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("native_rollout", ROOT / "scripts/native_vlm_rollout.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class Encoder:
    device = torch.device("cpu")  # Only the unit-test fake permits CPU.
    feature_dim = 2
    manifest = {"native_input_schema": "test"}

    def encode(self, obs):
        return np.array([obs.context["state"]["arm"]["x"], obs.context["gripper_command"]], dtype=np.float32)


class Head:
    feature_dim = 2

    class Normalizer:
        def normalize(self, actions):
            return actions

    normalizer = Normalizer()

    def deterministic_actions(self, features):
        actions = torch.zeros(len(features), 16, 7)
        actions[..., 0] = .2
        actions[..., 6] = -1
        return actions


class Client:
    instances = []

    def __init__(self, plan, folder, deadline):
        self.steps, self.closed = 0, False
        self.success_at = plan.get("test_success_at")
        self.folder = Path(folder)
        self.calls = []
        image = io.BytesIO()
        Image.new("RGB", (256, 256), (20, 30, 40)).save(image, format="PNG")
        encoded = base64.b64encode(image.getvalue()).decode()
        self.obs = dict(images=[encoded, encoded], instruction="lift object",
            raw_state=dict(eef_pos=[.1, .2, .3], eef_quat=[0., 0., 0., 1.], gripper_qpos=[.04, -.04]),
            native_steps=0, native_step_limit=280, success=False, done=False,
            action_space=r.ACTION_SPACE, executed=[], pool_sha256="pool", reset_stabilization_steps=10)
        self.instances.append(self)

    def call(self, request):
        self.calls.append(copy.deepcopy(request))
        if request["command"] == "reset":
            return copy.deepcopy(self.obs)
        assert request["command"] == "step"
        trace = []
        for action in request["actions"]:
            before = copy.deepcopy(self.obs["raw_state"])
            self.steps += 1
            self.obs["raw_state"]["eef_pos"][0] += float(action[0]) * .001
            success = self.steps == self.success_at
            trace.append(dict(native_step=self.steps, action=action, before_state=before,
                after_state=copy.deepcopy(self.obs["raw_state"]), success=success, scene_done=False, reward=float(success)))
            self.obs.update(native_steps=self.steps, success=success, done=success or self.steps == 280)
            if self.obs["done"]:
                break
        self.obs["executed"] = trace
        r.append(self.folder / "native-steps.jsonl", dict(steps=trace))
        return copy.deepcopy(self.obs)

    def close(self):
        self.closed = True


def case():
    return dict(task_id=1, trial_id=1000, scene_seed=5000, fresh_starts="unused-by-fake")


def episode(tmp_path, *, success_at=None, client=Client, execution_steps=16):
    plan = dict(split="train", test_success_at=success_at, execution_steps=execution_steps)
    return r.run_episode(plan, case(), tmp_path, Encoder(), Head(), {"sha256": "checkpoint"},
                         time.time()+60, client_factory=client)


def test_full_native_horizon_is_17_chunks_plus_8_steps_and_zero_teacher(tmp_path, monkeypatch):
    import qualify_mindpi_teacher
    monkeypatch.setattr(qualify_mindpi_teacher, "http_json", lambda *a, **k: pytest.fail("teacher call"))
    result, rows, features = episode(tmp_path / "student")
    assert result["native_steps"] == 280 and result["status"] == "native_horizon"
    assert result["student_queries"] == 18 and result["teacher_queries"] == 0
    assert len(rows) == len(features) == 18
    client = Client.instances[-1]
    assert client.closed
    assert [len(c["actions"]) for c in client.calls if c["command"] == "step"] == [16]*17 + [8]
    action = json.loads((tmp_path / "student/query-017/student-action.json").read_text())
    assert len(action["native_actions"]) == 16 and action["executed_steps"] == 8
    assert action["checkpoint_sha256"] == "checkpoint" and action["source_input_sha256"] == rows[-1]["input_sha256"]
    assert len((tmp_path / "student/student-steps.jsonl").read_text().splitlines()) == 280
    assert not list(tmp_path.rglob("teacher-draws.json"))


def test_terminal_success_stops_inside_coherent_chunk(tmp_path):
    result, rows, _ = episode(tmp_path / "student", success_at=19)
    assert result["success"] and result["status"] == "success" and result["native_steps"] == 19
    assert result["student_queries"] == 2
    receipt = json.loads((tmp_path / "student/query-001/student-action.json").read_text())
    assert receipt["executed_steps"] == 3 and len(receipt["native_actions"]) == 16
    assert len(rows) == 2


def test_four_step_execution_preserves_full_sixteen_step_forecasts(tmp_path):
    result, rows, _ = episode(tmp_path / "student", success_at=19, execution_steps=4)
    assert result["success"] and result["native_steps"] == 19 and len(rows) == 5
    assert result["forecast_horizon"] == 16 and result["execution_steps"] == 4
    client = Client.instances[-1]
    assert [len(c["actions"]) for c in client.calls if c["command"] == "step"] == [4]*5
    receipts = [json.loads(x) for x in (tmp_path / "student/telemetry.jsonl").read_text().splitlines()]
    assert [x["executed_steps"] for x in receipts] == [4, 4, 4, 4, 3]
    for row in receipts:
        assert row["forecast_horizon"] == 16 and row["execution_steps"] == 4
        assert len(row["native_actions"]) == 16 and len(row["requested_actions"]) == 4
        assert row["requested_actions"] == row["native_actions"][:4]
        assert "label_mask" not in row


@pytest.mark.parametrize("value", [0, 17, 4.0, True])
def test_invalid_execution_prefix_rejected(value):
    with pytest.raises(ValueError, match="integer in"):
        r.execution_steps({"execution_steps": value})


def test_cleanup_and_receipts_survive_rpc_failure(tmp_path):
    class FailedClient(Client):
        def call(self, request):
            if request["command"] == "step":
                raise TimeoutError("fake RPC deadline")
            return super().call(request)

        def close(self):
            super().close()
            raise RuntimeError("fake close failure")

    result, rows, _ = episode(tmp_path / "student", client=FailedClient)
    assert result["status"] == "incomplete" and "RPC deadline" in result["error"]
    assert "close failure" in result["cleanup_error"] and Client.instances[-1].closed
    assert len(rows) == 1 and (tmp_path / "student/final-observation/observation.json").exists()


def test_manifest_guard_and_cached_live_parity_detect_changed_encoder(tmp_path):
    encoder, head = Encoder(), Head()
    r.require_manifest(encoder, {"encoder_manifest": encoder.manifest}, head)
    with pytest.raises(ValueError, match="manifest"):
        r.require_manifest(encoder, {"encoder_manifest": {"runtime": "different"}}, head)
    _, rows, features = episode(tmp_path / "student", success_at=1)
    cache = tmp_path / "features.pt"
    torch.save(dict(schema=r.CACHE_SCHEMA, encoder_manifest=encoder.manifest,
                    rows=rows, features=torch.stack(features)), cache)
    checks = r.feature_parity(encoder, head, cache)
    assert checks[0]["feature_max_abs"] == 0 and checks[0]["action_max_abs"] == 0
    class DifferentEncoder(Encoder):
        def encode(self, obs):
            return super().encode(obs)+.1
    with pytest.raises(AssertionError):
        r.feature_parity(DifferentEncoder(), head, cache)


def test_replay_uses_actual_executed_actions_and_compares_every_native_state(tmp_path, monkeypatch):
    source = tmp_path / "source"
    episode(source, success_at=19)
    monkeypatch.setattr(r, "validate_pool", lambda c: (None, {"sha256": "pool"}))
    plan = dict(split="diagnostic", cases=[case()], test_success_at=19)
    result = r.replay_episode(plan, source, tmp_path / "replay", time.time()+60, Client)
    assert result["passed"] and result["success"] and result["native_steps"] == 19
    assert result["teacher_queries"] == result["student_queries"] == 0
    assert max(result["max_state_abs_error"].values()) == 0
    calls = Client.instances[-1].calls
    assert [len(x["actions"]) for x in calls if x["command"] == "step"] == [16, 3]
    chunks = [json.loads(x) for x in (source / "native-steps.jsonl").read_text().splitlines()]
    chunks[0]["steps"][4]["after_state"]["eef_pos"][0] += .01
    (source / "native-steps.jsonl").write_text("\n".join(json.dumps(c) for c in chunks)+"\n")
    result = r.replay_episode(plan, source, tmp_path / "bad-replay", time.time()+60, Client)
    assert not result["passed"] and not result["strict_state_parity"]
    assert result["task_outcome_parity"] and result["step_outcome_parity"]
    assert result["first_state_mismatches"][0]["native_step"] == 5
    assert result["max_state_abs_error"]["eef_pos"] == pytest.approx(.01)
    assert result["state_error_units"]["eef_pos"] == "meters"
    assert Client.instances[-1].closed


def test_plan_requires_split_unique_cases_and_cuda(monkeypatch):
    monkeypatch.setattr(r, "validate_pool", lambda c: None)
    plan = dict(split="gate", cases=[case()], checkpoints=[dict(name="mse-after", path="student.pt")],
                student=dict(model="500m", snapshot="model", device="cuda"))
    r.validate_plan(plan)
    plan["student"]["device"] = "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        r.validate_plan(plan)
    plan["student"]["device"] = "cuda"
    plan["split"] = "unknown"
    with pytest.raises(ValueError, match="Declare split"):
        r.validate_plan(plan)
