"""Use real task definitions, pinned layouts and Rollouts.evaluate with simulated workers."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_public_libero as live


def test_requires_cuda_before_fitting(monkeypatch, tmp_path):
    monkeypatch.setattr(live.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        live.run(tmp_path / "fresh", 1)
    assert not (tmp_path / "fresh").exists()


def test_incompatible_renderer_stops_before_training(tmp_path, monkeypatch):
    closed = []
    client = SimpleNamespace(call=lambda _: {}, close=lambda: closed.append(True))
    monkeypatch.setattr(live, "PosterClient", lambda *args: client)
    monkeypatch.setattr(live, "native_observation", lambda obs: obs)
    monkeypatch.setattr(live, "input_sha256", lambda _: "different-input")
    monkeypatch.setattr(live, "preflight", lambda: None)
    monkeypatch.setattr(live, "run_mindpi", lambda *_a, **_k: pytest.fail("Unexpected fit"))
    with pytest.raises(ValueError, match="Initial observation mismatch"):
        live.run(tmp_path / "check", 1)
    assert closed == [True]


def test_confirmation_data_and_guards(tmp_path):
    proofs, expected = live.prepare_layouts(tmp_path)
    assert sum(len(seeds) for seeds in expected.values()) == 250
    for slug, proof in proofs.items():
        path = tmp_path / "pools" / f"{slug}_confirm.npy"
        assert live.digest(path) == proof["sha256"]
        states = np.load(path, allow_pickle=False)
        assert states.shape == (50, proof["state_dim"]) and np.isfinite(states).all()
        assert len(np.unique(states, axis=0)) == 50
    task = live.TASKS[0]
    slug = task["slug"]
    rows = [
        dict(seed=seed, first_input=r["first_input"], pool_sha256=proofs[slug]["sha256"],
             checkpoint="fresh", teacher_queries=0, native_steps=200, success=False)
        for seed, r in expected[slug].items()
    ]
    summary = dict(episodes=rows, teacher_queries=0, checkpoint="fresh", task=slug)
    for key, wrong in (("teacher_queries", 1), ("first_input", "bad"), ("seed", 10001)):
        old, rows[0][key] = rows[0][key], wrong
        with pytest.raises(ValueError):
            live.compare(task, "opd", summary, "fresh", proofs[slug], expected[slug])
        rows[0][key] = old


def test_fresh_results_independent_of_published_counts(monkeypatch, tmp_path):
    refs = tmp_path / "reference"
    refs.mkdir()
    _, expected = live.prepare_layouts(refs)

    def fit(out, *, device):
        assert device == "cuda"
        fits = {}
        for slug in expected:
            fits[slug] = {}
            for arm in live.ARMS:
                path = out / f"{slug}-{arm}.pt"
                path.write_bytes(path.name.encode())
                fits[slug][arm] = dict(checkpoint=path.name)
        return fits

    class MockWorkers(live.Rollouts):
        def __init__(self, pc, out, workers):
            self.t0 = 0
            self.out = out
            self.clients = []
            self.pool = ThreadPoolExecutor(workers)
            self.model = SimpleNamespace(manifest=live.read(out / "encoder.json"))

        def run_one(self, case, folder, head, sha, pool_hash):
            seed = case["scene_seed"]
            assert case["split"] == "confirm"
            return dict(seed=seed, checkpoint=sha, pool_sha256=pool_hash, success=False,
                        native_steps=case["horizon"], teacher_queries=0,
                        first_input=expected[case["slug"]][seed]["first_input"])

    def load(path):
        return None, dict(encoder_manifest=live.read(path.parents[1] / "encoder.json"))

    monkeypatch.setattr(live, "preflight", lambda: None)
    monkeypatch.setattr(live, "check_renderer", lambda out, expected: None)
    monkeypatch.setattr(live, "run_mindpi", fit)
    monkeypatch.setattr(live, "Rollouts", MockWorkers)
    monkeypatch.setattr("mindpi_poster_rollouts.load_native_checkpoint", load)
    monkeypatch.setitem(live.SPLITS, "confirm", live.SEEDS)
    monkeypatch.setattr(live.torch, "set_num_threads", lambda n: None)
    out = tmp_path / "outputs"
    result = live.run(out, 2)
    assert live.read(out / "results.json") == result
    assert result["teacher_queries"] == 0
    for arm, count in dict(warm=22, demos=121, weighted=148, opd=128).items():
        assert result["totals"][arm] == dict(archived=count, fresh=0, starts=250)
    with pytest.raises(FileExistsError):
        live.run(out, 2)
