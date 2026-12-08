import math

import pytest
import torch

from ssr_opd.native_chunk import (
    CHUNK,
    NativeActionNormalizer,
    NativeChunkHead,
    chunk_state_losses,
    fit_feature_calibration,
    load_native_checkpoint,
    replay_weights,
    save_native_checkpoint,
)


def stats():
    # Asymmetric rotation bounds catch assumptions of one scale or cm units.
    return dict(min=[-0.9, -0.8, -0.7, -0.2, -0.4, -0.3, 0.0],
                max=[0.8, 0.7, 0.9, 0.3, 0.2, 0.4, 1.0],
                mask=[True] * 6 + [False])


def calibration(dim=3):
    return dict(mean=torch.zeros(dim), scale=torch.ones(dim),
                metadata={"kind": "test-declared-fixed"})


def test_native_minmax_round_trip_and_binary_gripper_direction():
    norm = NativeActionNormalizer(stats())
    normalized = torch.linspace(-1, 1, 16 * 6).reshape(16, 6)
    logits = torch.tensor([-2., 2.] * 8)
    native = norm.decode(normalized, logits)
    assert native[0, 6] == -1  # open
    assert native[1, 6] == 1   # close
    recovered = norm.normalize(native)
    torch.testing.assert_close(recovered[:, :6], normalized)
    torch.testing.assert_close(recovered[:, 6], (logits >= 0).float())
    native[0, 6] = 0
    with pytest.raises(ValueError, match="no macro hold"):
        norm.normalize(native)
    invalid = stats()
    invalid["mask"][3] = False
    with pytest.raises(ValueError, match="six min/max"):
        NativeActionNormalizer(invalid)


def test_nll_matches_analytical_global_gaussian_bernoulli_mixture():
    torch.manual_seed(12)
    prediction = dict(means=torch.randn(2, 2, 16, 6) * 0.1,
                      std=torch.ones(2, 2, 16, 6) * 0.25,
                      grip_logits=torch.randn(2, 2, 16),
                      mix_logits=torch.tensor([[1., -1.], [-0.5, 0.5]]))
    targets = torch.randn(2, 2, 16, 7) * 0.2
    targets[..., 6] = torch.randint(0, 2, (2, 2, 16)).float()
    expected = []
    for batch in range(2):
        draw_losses = []
        for draw in range(2):
            components = []
            for mode in range(2):
                arm_dist = torch.distributions.Normal(
                    prediction["means"][batch, mode], prediction["std"][batch, mode])
                grip_dist = torch.distributions.Bernoulli(
                    logits=prediction["grip_logits"][batch, mode])
                joint = (arm_dist.log_prob(targets[batch, draw, :, :6]).sum()
                         + grip_dist.log_prob(targets[batch, draw, :, 6]).sum()
                         + prediction["mix_logits"][batch].log_softmax(-1)[mode])
                components.append(joint)
            draw_losses.append(-torch.logsumexp(torch.stack(components), 0) / CHUNK)
        expected.append(torch.stack(draw_losses).mean())
    torch.testing.assert_close(chunk_state_losses(prediction, targets, "nll"),
                               torch.stack(expected))


def test_mixture_is_coherent_across_whole_chunk_not_independent_per_step():
    prediction = dict(means=torch.stack((torch.full((16, 6), -0.6),
                                        torch.full((16, 6), 0.6)))[None],
                      std=torch.full((1, 2, 16, 6), 0.05),
                      grip_logits=torch.zeros(1, 2, 16), mix_logits=torch.zeros(1, 2))
    coherent = torch.zeros(1, 2, 16, 7)
    coherent[0, 0, :, :6] = -0.6
    coherent[0, 1, :, :6] = 0.6
    hybrid = coherent.clone()
    hybrid[:, :, ::2, :6] *= -1
    good = chunk_state_losses(prediction, coherent, "nll")
    bad = chunk_state_losses(prediction, hybrid, "nll")
    assert (bad - good).item() > 800  # per-step component switching would give equal density


def test_mse_uses_executed_draw_zero_and_gripper_bce_only():
    prediction = dict(means=torch.zeros(1, 1, 16, 6), grip_logits=torch.zeros(1, 1, 16))
    targets = torch.zeros(1, 2, 16, 7)
    targets[:, 0, :, :6] = 0.5
    targets[:, 1] = 1
    expected = 0.25 + math.log(2)
    actual = chunk_state_losses(prediction, targets, "mse")
    assert actual.item() == pytest.approx(expected)
    targets[:, 1, :, :6] = -0.9
    torch.testing.assert_close(chunk_state_losses(prediction, targets, "mse"), actual)


def test_two_teacher_draws_are_equally_weighted_and_mask_is_label_availability():
    prediction = dict(means=torch.zeros(1, 2, 16, 6), std=torch.full((1, 2, 16, 6), 0.25),
                      grip_logits=torch.zeros(1, 2, 16), mix_logits=torch.zeros(1, 2))
    labels = torch.zeros(1, 2, 16, 7)
    labels[:, 1, 2:, :6] = 0.5
    joint = chunk_state_losses(prediction, labels, "nll")
    first = chunk_state_losses(prediction, labels[:, :1].expand(-1, 2, -1, -1), "nll")
    second = chunk_state_losses(prediction, labels[:, 1:].expand(-1, 2, -1, -1), "nll")
    torch.testing.assert_close(joint, (first + second) / 2)
    # Executing only two actions does not implicitly drop the remaining forecast.
    mask = torch.arange(CHUNK)[None] < 2
    genuinely_partial = chunk_state_losses(prediction, labels, "nll", mask)
    assert joint.item() > genuinely_partial.item() + 4
    with pytest.raises(ValueError, match="at least one"):
        chunk_state_losses(prediction, labels, "nll", torch.zeros(1, 16, dtype=torch.bool))


def test_std_floor_applies_to_translation_and_rotation_with_finite_gradient():
    head = NativeChunkHead(3, "nll", stats(), calibration())
    with torch.no_grad():
        head.scales.bias.fill_(-100)
    features = torch.ones(2, 3)
    prediction = head(features)
    assert prediction["std"].min().item() == pytest.approx(0.05)
    labels = torch.zeros(2, 2, 16, 7)
    labels[:, :, :, 3:6] = 0.1
    loss = chunk_state_losses(prediction, labels, "nll").mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters())


def test_replay_ratio_is_group_mass_not_each_sample_weight():
    weights = replay_weights(["demo"] * 9 + ["correction"] * 2)
    assert weights[:9].sum().item() == pytest.approx(2 / 3)
    assert weights[9:].sum().item() == pytest.approx(1 / 3)
    torch.testing.assert_close(replay_weights(["demo"] * 3), torch.full((3,), 1 / 3))
    torch.testing.assert_close(replay_weights(["correction"] * 2), torch.full((2,), 0.5))
    with pytest.raises(ValueError):
        replay_weights(["validation"])


@pytest.mark.parametrize("objective", ["mse", "nll"])
def test_portable_checkpoint_preserves_native_actions_and_frozen_calibration(tmp_path, objective):
    train = torch.tensor([[1., 2., 3.], [3., 4., 3.], [2., 1., 3.]])
    fixed = fit_feature_calibration(train)
    head = NativeChunkHead(3, objective, stats(), fixed)
    unseen = torch.tensor([[10., 20., 30.]])
    expected = head.deterministic_actions(unseen)
    path = tmp_path / "student.pt"
    manifest = {"model_id": "test-base-vlm", "revision": "exact-test-pin", "history_mode": "none"}
    save_native_checkpoint(path, head, encoder_manifest=manifest,
                           training_metadata={"executed_steps": [2, 16, 9]})
    restored, payload = load_native_checkpoint(path)
    torch.testing.assert_close(restored.deterministic_actions(unseen), expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.feature_mean, fixed["mean"], rtol=0, atol=0)
    torch.testing.assert_close(restored.feature_scale, fixed["scale"], rtol=0, atol=0)
    assert payload["encoder_manifest"] == manifest
    assert payload["action_stats"] == stats()
    assert payload["native_gripper"] == {"close": 1, "open": -1}
    assert payload["training"]["executed_steps"] == [2, 16, 9]


def test_mse_and_nll_share_same_seeded_trunk():
    torch.manual_seed(31)
    mse = NativeChunkHead(3, "mse", stats(), calibration())
    torch.manual_seed(31)
    nll = NativeChunkHead(3, "nll", stats(), calibration())
    for a, b in zip(mse.trunk.parameters(), nll.trunk.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
