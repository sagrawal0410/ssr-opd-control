"""Small numeric checks for the MindPI implementation of the poster protocol."""
import json

import numpy as np
import pytest
import torch

from edge_scheduler.lepig import FisherPosterior
from scripts import mindpi_poster_learning as poster
from ssr_opd.native_chunk import (
    NativeChunkHead,
    fit_feature_calibration,
    load_native_checkpoint,
    save_native_checkpoint,
)


@pytest.fixture
def data():
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(4, 6, generator=gen)
    x[:, -1] = torch.tensor([1, -1, 1, -1])
    y = torch.zeros(4, 2, 16, 7)
    y[:, 0, :, -1] = 1
    y[:, 1, :, -1] = -1
    y[:, 1, :, 0] = 0.6
    stats = dict(min=[-1.] * 6 + [0.], max=[1.] * 7, mask=[True] * 6 + [False])
    return x, y, fit_feature_calibration(x[:3]), stats, ["demo"] * 3 + ["correction"]


def test_fit_portable_fresh_weighted_two_draw_native_head(data, tmp_path):
    x, y, calibration, *_ = data
    before = torch.random.get_rng_state()
    head, meta = poster.fit(*data, updates=3, seed=11)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert not head.training and head.hidden == 128 and head.objective == "nll"
    assert meta["replay_weights"] == pytest.approx(np.array([2, 2, 2, 1]) / 7)
    assert meta["demo_share"] == 0.75 and len(meta["loss_history"]) == 3
    assert meta["jitter_excluded_indices"] == [5]
    assert torch.equal(head.feature_mean, calibration["mean"])
    jittered = poster._Jitter()(x)
    assert torch.equal(x[:, -1], jittered[:, -1])
    assert not torch.equal(x[:, :-1], jittered[:, :-1])
    _, repeated = poster.fit(*data, updates=3, seed=11)
    assert repeated == meta
    changed = y.clone()
    changed[:, 1] = y[:, 0]
    _, other = poster.fit(x, changed, *data[2:], updates=3, seed=11)
    assert other["loss_history"][0] != meta["loss_history"][0]
    path = tmp_path / "native.pt"
    save_native_checkpoint(path, head, encoder_manifest={"encoder": "fixture"},
                           training_metadata=meta)
    restored, payload = load_native_checkpoint(path)
    assert payload["training"] == meta
    torch.testing.assert_close(restored.deterministic_actions(x), head.deterministic_actions(x))


def test_guard_uses_actual_successful_demo_count_and_enforces_two_draws(data):
    x, y, calibration, stats, origins = data
    assert poster.correction_capacity(18, 3) == 3
    assert poster.correction_capacity(20, 6) == 0
    with pytest.raises(ValueError, match="75%"):
        poster.fit(x, y, calibration, stats, ["demo", "correction"] * 2, 2, 7)
    with pytest.raises(ValueError, match="K=2"):
        poster.fit(x, y[:, :1], calibration, stats, origins, 2, 7)


def test_laplace_matches_poster_fisher_on_train_only(data):
    x, _, calibration, stats, _ = data
    head = NativeChunkHead(x.shape[1], "nll", stats, calibration, hidden=8)
    # Vary the mode weights, step and XYZ precision. Ignore the rotation dimensions.
    with torch.no_grad():
        head.scales.bias.copy_(torch.linspace(-3, 1, 2 * 16 * 6))
        pred = head(x[:3])
        phi = head.trunk((x - head.feature_mean) / head.feature_scale).double().numpy()
        inv_var = pred["std"][..., :3].pow(-2).mean(dim=(2, 3))
        kappa = (pred["mix_logits"].softmax(-1) * inv_var).sum(-1).numpy()
    post = FisherPosterior(8, prior_precision=1.0)
    post.absorb(phi[:3], kappa)
    post.refresh()
    expected = np.einsum("nd,dk,nk->n", phi, post.S, phi)
    measured = poster._laplace_scores(head, x[:3], x)
    np.testing.assert_allclose(measured, expected, rtol=1e-5, atol=1e-7)
    again = poster._laplace_scores(head, x[:3], torch.cat([x, x[3:].repeat(5, 1)]))
    np.testing.assert_allclose(again[:4], measured, rtol=1e-5)


def test_tiers_include_successes_for_thresholds_but_never_request_them(monkeypatch):
    # First failed episode gets a demonstration. Remove it to recompute Tier C.
    scores = np.zeros((5, 20))
    scores[0, 0] = 102
    scores[1, 0] = 101
    scores[2, [0, 1, 2, 4, 6]] = [99, 98, 97, 96, 95]
    scores[3, [0, 2, 4]] = [94, 93, 92]
    monkeypatch.setattr(poster, "_laplace_scores", lambda *args: scores.ravel())
    eps = [dict(seed=s, success=s == 0, x=torch.zeros(20, 6)) for s in range(5)]
    out = poster.select(None, None, eps, n_demo=9, n_corr=2, max_demos=1)
    json.dumps(out, allow_nan=False)
    assert out["demos"] == [1]
    assert out["thresholds"]["tau_demo"] == pytest.approx(np.quantile(scores, 0.95))
    assert out["thresholds"]["tau_corr_remaining"] == 0.0
    assert out["budget"]["correction_cap"] == 4
    assert out["budget"]["eligible_corrections"] == 6
    assert [(r["seed"], r["turn"]) for r in out["corrections"]] == [(2, 0), (2, 2),
                                                                    (2, 4), (3, 0)]
    scores[:] = 2.0  # exact quantile ties are below the strict > cutoff
    out = poster.select(None, None, eps, n_demo=9, n_corr=0, max_demos=3)
    assert out["demos"] == out["corrections"] == []


def test_gate_reproduces_poster_decision_and_paired_statistics():
    current = [True] * 5 + [False] * 15
    best = [True] * 3 + [False] * 2 + [True] * 8 + [False] * 7
    out = poster.gate(current, {"blocked": [True] * 2 + [False] * 18, "winner": best})
    json.dumps(out, allow_nan=False)
    assert out["chosen"] == "winner" and out["deploy"]
    row = out["candidates"][1]
    assert row["successes"] == 11 and row["lost"] == [3, 4]
    assert row["gained"] == list(range(5, 13)) and row["mcnemar_one_sided_p"] == 56 / 1024
    assert poster.gate(current, {"one": [True] * 6 + [False] * 14})["chosen"] is None
    two = [True] * 7 + [False] * 13
    assert poster.gate(current, {"first": two, "tied": two})["chosen"] == "first"
    with pytest.raises(ValueError, match="20 paired"):
        poster.gate(current, {"incomplete": best[:-1]})
