import json

import numpy as np
import pytest
import torch

from scripts import public_mindpi as public


def test_recorded_fit_inputs_and_control_weights():
    plan = public._read(public.DATA / "plan.json")
    policies = public._read(public.DATA / "policies.json")
    receipts = public._read(public.DATA / "train.json")
    budgets = dict.fromkeys(public.ARMS, 0)
    with np.load(public.DATA / "train.npz", allow_pickle=False) as arrays:
        for slug, stages in plan["tasks"].items():
            specs = policies[slug]
            inputs = dict(public._inputs(
                arrays, slug, stages, specs, receipts["encoder"]["feature_dim"]
            ))
            for key, group in inputs.items():
                n = len(group["x"])
                budgets[key] += n
                assert n == specs[key]["labels"]
                assert group["calibration"] is inputs["warm"]["calibration"]
                assert torch.equal(group["x"][:specs["warm"]["labels"]], inputs["warm"]["x"])
                if key in ("warm", "demos", "weighted"):
                    assert set(group["origins"]) == {"demo"}
            assert inputs["demos"]["replay_groups"] is None
            assert inputs["opd"]["replay_groups"] is None
            assert inputs["weighted"]["replay_groups"].count("correction") > 0
            slots = {r["slot"] for stage in stages for r in stage["replacements"]}
            for key in ("demos", "weighted"):
                for tensor in ("x", "y"):
                    lhs, rhs = inputs["opd"][tensor], inputs[key][tensor]
                    prefix = min(len(lhs), len(rhs))
                    changed = (lhs[:prefix] != rhs[:prefix]).flatten(1).any(1)
                    expected = {i for i in slots if i < prefix}
                    assert set(changed.nonzero().flatten().tolist()) == expected
    assert budgets == {"warm": 76, "demos": 271, "weighted": 242, "opd": 264}


def test_all_tasks_save_reload_and_score_without_a_teacher(tmp_path, monkeypatch):
    refit = public._fit_and_verify

    def short_fit(path, inputs, metadata):
        return refit(path, {**inputs, "updates": 1}, metadata)

    monkeypatch.setattr(public, "_fit_and_verify", short_fit)
    fits = public.run_mindpi(tmp_path)
    assert len(fits) == 5
    for arms in fits.values():
        assert tuple(arms) == public.ARMS
        for info in arms.values():
            assert info["updates"] == 1 and np.isfinite(info["training_nll"])
            assert (tmp_path / info["checkpoint"]).is_file()
            assert "successes" not in info


def test_bad_archive_fails_before_fitting(tmp_path, monkeypatch):
    (tmp_path / "train.json").write_text(json.dumps({"sha256": "wrong"}))
    (tmp_path / "train.npz").write_bytes(b"corrupt")
    monkeypatch.setattr(public, "DATA", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        public.run_mindpi(tmp_path / "out")
    assert not (tmp_path / "out").exists()
