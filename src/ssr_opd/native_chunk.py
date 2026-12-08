"""Small native LIBERO chunk students, independent of the PEAR macro action head.

Each observation has two genuine teacher forecasts [2, 16, 7]. MSE uses draw 0;
NLL fits a two-component *whole-chunk* Gaussian-arm/Bernoulli-gripper mixture.
Its loss is sample forward-KL (teacher entropy omitted), not a policy gradient.
All six arm coordinates are normalized native OSC commands, not cm macros.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CHUNK = 16
ACTION_SPACE = "libero-relative-osc-pose-native-gripper-v1"


class NativeActionNormalizer:
    """Invert released right-arm min/max statistics; +1 closes, -1 opens."""

    def __init__(self, teacher_stats):
        self.metadata = json.loads(json.dumps(teacher_stats, allow_nan=False))
        low = torch.as_tensor(teacher_stats["min"], dtype=torch.float32)
        high = torch.as_tensor(teacher_stats["max"], dtype=torch.float32)
        mask = torch.as_tensor(teacher_stats["mask"], dtype=torch.bool)
        if (low.shape != (7,) or high.shape != (7,) or mask.shape != (7,)
                or not torch.isfinite(low).all() or not torch.isfinite(high).all()
                or not (high[:6] > low[:6]).all() or not mask[:6].all() or mask[6]):
            raise ValueError("Require six min/max-normalized arm coordinates and binary gripper")
        self.low, self.high = low[:6], high[:6]

    def normalize(self, actions):
        if actions.shape[-1] != 7 or not torch.isfinite(actions).all():
            raise ValueError("Native actions must be finite [...,7] tensors")
        grip = actions[..., 6]
        if not ((grip == 1) | (grip == -1)).all():
            raise ValueError("Native gripper must be +1 close or -1 open; no macro hold token")
        low, high = self.low.to(actions), self.high.to(actions)
        arms = 2 * (actions[..., :6] - low) / (high - low) - 1
        if (arms.abs() > 1 + 1e-5).any():
            raise ValueError("Action exceeds declared teacher normalization bounds")
        return torch.cat((arms.clamp(-1, 1), ((grip + 1) / 2).unsqueeze(-1)), -1)

    def decode(self, means, close_logits):
        low, high = self.low.to(means), self.high.to(means)
        arms = (means.clamp(-1, 1) + 1) * (high - low) / 2 + low
        grip = torch.where(close_logits >= 0, 1., -1.)
        return torch.cat((arms, grip.unsqueeze(-1)), -1)


def fit_feature_calibration(training_features, *, min_scale=0.05):
    """Call once on warmstart TRAIN features, then reuse for every branch/round.

Callers may instead supply fixed block-aware mean/scale vectors. No validation
observations or correction-round refits belong in this calibration.
"""
    x = torch.as_tensor(training_features, dtype=torch.float32).detach().cpu()
    if (x.ndim != 2 or len(x) < 2 or x.shape[1] < 1 or not torch.isfinite(x).all()
            or not math.isfinite(min_scale) or min_scale <= 0):
        raise ValueError("Calibration requires at least two finite TRAIN observations")
    return dict(mean=x.mean(0), scale=x.std(0, correction=0).clamp_min(min_scale),
                metadata=dict(kind="fixed-warmstart-train-population-statistics",
                              observations=len(x), min_scale=min_scale))


class NativeChunkHead(nn.Module):
    def __init__(self, feature_dim, objective, action_stats, calibration, *, hidden=128,
                 min_std=0.05):
        super().__init__()
        if objective not in {"mse", "nll"} or feature_dim < 1 or hidden < 1:
            raise ValueError("Require positive dimensions and objective mse or nll")
        if not math.isfinite(min_std) or not 0.05 <= min_std < 0.25:
            raise ValueError("Normalized standard-deviation floor must be in [0.05,0.25)")
        self.feature_dim, self.objective = feature_dim, objective
        self.hidden, self.min_std = hidden, float(min_std)
        self.normalizer = NativeActionNormalizer(action_stats)
        self.calibration_metadata = json.loads(json.dumps(calibration["metadata"], allow_nan=False))
        for key in ("mean", "scale"):
            value = torch.as_tensor(calibration[key], dtype=torch.float32).detach().cpu().clone()
            if (value.shape != (feature_dim,) or not torch.isfinite(value).all()
                    or (key == "scale" and not (value > 0).all())):
                raise ValueError("Require finite fixed feature mean/positive scale vectors")
            self.register_buffer("feature_" + key, value)
        self.trunk = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh())
        components = 1 if objective == "mse" else 2
        self.means = nn.Linear(hidden, components * CHUNK * 6)
        self.grip = nn.Linear(hidden, components * CHUNK)
        if objective == "nll":
            self.mix = nn.Linear(hidden, 2)
            self.scales = nn.Linear(hidden, 2 * CHUNK * 6)
            nn.init.zeros_(self.scales.weight)
            nn.init.constant_(self.scales.bias, math.log(math.expm1(0.25 - min_std)))

    def forward(self, features):
        if (features.ndim != 2 or features.shape[1] != self.feature_dim
                or not torch.isfinite(features).all()):
            raise ValueError("Require finite [batch,feature_dim] observations")
        z = self.trunk((features - self.feature_mean) / self.feature_scale)
        count = 1 if self.objective == "mse" else 2
        result = dict(means=self.means(z).tanh().reshape(-1, count, CHUNK, 6),
                      grip_logits=self.grip(z).reshape(-1, count, CHUNK))
        if self.objective == "nll":
            result.update(mix_logits=self.mix(z),
                          std=F.softplus(self.scales(z)).reshape(-1, 2, CHUNK, 6) + self.min_std)
        return result

    def state_losses(self, features, native_actions, label_mask=None):
        targets = self.normalizer.normalize(native_actions)
        return chunk_state_losses(self(features), targets, self.objective, label_mask)

    @torch.no_grad()
    def deterministic_actions(self, features):
        prediction = self(features)
        batch = torch.arange(len(features), device=features.device)
        # Pick one coherent component for the entire chunk; never density MAP.
        component = (prediction["mix_logits"].argmax(-1) if self.objective == "nll"
                     else torch.zeros(len(features), dtype=torch.long, device=features.device))
        return self.normalizer.decode(prediction["means"][batch, component],
                                      prediction["grip_logits"][batch, component])


def chunk_state_losses(prediction, targets, objective, label_mask=None):
    """Return one loss per state. Targets are [B,2,16,7], grip 0=open/1=close.

The mixture component is global across the complete chunk. NLL sums joint arm
and gripper log-probabilities before logsumexp, divides by labeled steps, then
averages the two teacher draws. MSE averages arm coordinates + gripper BCE.
`label_mask` only denotes genuinely unavailable forecast labels, NEVER the
number of actions executed before episode termination. Full teacher forecasts
remain supervised even when native execution ends before step 16.
"""
    if (targets.ndim != 4 or targets.shape[1:] != (2, CHUNK, 7)
            or not torch.isfinite(targets).all()
            or not ((targets[..., 6] == 0) | (targets[..., 6] == 1)).all()):
        raise ValueError("Require two finite normalized forecasts [batch,2,16,7]")
    mask = (torch.ones(targets.shape[0], CHUNK, dtype=torch.bool, device=targets.device)
            if label_mask is None else torch.as_tensor(label_mask, device=targets.device))
    if (mask.dtype != torch.bool or mask.shape != (len(targets), CHUNK)
            or not mask.any(-1).all()):
        raise ValueError("Label mask must be boolean [batch,16] with at least one label per state")
    steps = mask.sum(-1)
    if objective == "mse":
        arm = (prediction["means"][:, 0] - targets[:, 0, :, :6]).square().mean(-1)
        grip = F.binary_cross_entropy_with_logits(
            prediction["grip_logits"][:, 0], targets[:, 0, :, 6], reduction="none")
        return ((arm + grip) * mask).sum(-1) / steps
    if objective != "nll":
        raise ValueError("Unknown objective")
    means, std = prediction["means"][:, None], prediction["std"][:, None]
    arms = targets[:, :, None, :, :6]
    log_arm = (-0.5 * ((arms - means) / std).square()
               - std.log() - 0.5 * math.log(2 * math.pi)).sum(-1)
    logits = prediction["grip_logits"][:, None].expand_as(log_arm)
    grip = targets[:, :, None, :, 6].expand_as(log_arm)
    log_grip = -F.binary_cross_entropy_with_logits(logits, grip, reduction="none")
    log_component = ((log_arm + log_grip) * mask[:, None, None]).sum(-1)
    log_density = torch.logsumexp(
        log_component + prediction["mix_logits"].log_softmax(-1)[:, None], -1)
    return (-log_density / steps[:, None]).mean(-1)


def replay_weights(origins, *, demo_to_correction=2.0):
    """Aggregate demo:correction mass is 2:1, irrespective of group sizes."""
    if (not origins or set(origins) - {"demo", "correction"}
            or not math.isfinite(demo_to_correction) or demo_to_correction <= 0):
        raise ValueError("Require demo/correction origins and a positive replay ratio")
    n_demo, n_corr = origins.count("demo"), origins.count("correction")
    weight = [demo_to_correction / n_demo if origin == "demo" else 1.0 / n_corr
              for origin in origins]
    result = torch.tensor(weight, dtype=torch.float32)
    return result / result.sum()


def train_native_head(features, native_actions, *, origins, action_stats, calibration,
                      encoder_manifest, objective, updates=400, seed=7, batch_size=16,
                      lr=3e-4, weight_decay=1e-2, demo_to_correction=2.0,
                      label_mask=None, executed_steps=None):
    """Fresh CPU AdamW fit on cumulative TRAIN data; no teacher/VLM calls.

Uniform minibatches use importance weights for the declared aggregate replay
ratio. Both objectives share trunk/seed/update budget. Model and optimizer are
always new. Call only after the teacher passes native closed-loop qualification.
"""
    x = torch.as_tensor(features, dtype=torch.float32).detach().cpu()
    y = torch.as_tensor(native_actions, dtype=torch.float32).detach().cpu()
    if (x.ndim != 2 or len(x) == 0 or not torch.isfinite(x).all()
            or len(y) != len(x) or len(origins) != len(x)
            or updates < 1 or batch_size < 1):
        raise ValueError("Require matching nonempty TRAIN features, labels, origins and fit budget")
    mask = None if label_mask is None else torch.as_tensor(label_mask).cpu()
    # This metadata records physics execution, not teacher label availability.
    executed = None if executed_steps is None else torch.as_tensor(executed_steps).cpu()
    if executed is not None and (executed.shape != (len(x),) or not torch.isfinite(executed).all()
                                 or not ((executed >= 0) & (executed <= CHUNK)).all()
                                 or not (executed == executed.long()).all()):
        raise ValueError("Executed steps must be integers in [0,16] per observation")
    manifest = json.loads(json.dumps(encoder_manifest, allow_nan=False))
    if not manifest:
        raise ValueError("Exact encoder manifest is required")
    weights = replay_weights(list(origins), demo_to_correction=demo_to_correction)
    # fork_rng avoids perturbing the caller's teacher-draw RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = NativeChunkHead(x.shape[1], objective, action_stats, calibration)
        # Validate all labels and masks, not only randomly encountered minibatches.
        with torch.no_grad():
            head.state_losses(x, y, mask)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        generator = torch.Generator().manual_seed(seed + 1)
        losses = []
        for _ in range(updates):
            index = torch.randint(len(x), (min(batch_size, len(x)),), generator=generator)
            optimizer.zero_grad(set_to_none=True)
            per_state = head.state_losses(x[index], y[index], None if mask is None else mask[index])
            loss = (per_state * weights[index] * len(x)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite native-chunk loss")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    metadata = dict(objective=objective, states=len(x), teacher_draws_per_state=2,
                    demos=list(origins).count("demo"),
                    corrections=list(origins).count("correction"),
                    demo_to_correction=demo_to_correction, replay_weights=weights.tolist(),
                    optimizer="fresh-AdamW", initialized="scratch", updates=updates, seed=seed,
                    batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                    label_mask=None if mask is None else mask.tolist(),
                    executed_steps=None if executed is None else executed.tolist(),
                    loss_history=losses, encoder_manifest=manifest)
    return head.eval(), metadata


def save_native_checkpoint(path, head, *, encoder_manifest, training_metadata):
    """Portable tensor/JSON checkpoint; no optimizer or executable pickled model."""
    metadata = json.loads(json.dumps(dict(encoder_manifest=encoder_manifest,
                                        training=training_metadata), allow_nan=False))
    if not metadata["encoder_manifest"]:
        raise ValueError("Exact encoder manifest is required")
    payload = dict(schema="native-chunk-student-v1", action_space=ACTION_SPACE,
                   chunk_steps=CHUNK, native_gripper={"close": 1, "open": -1},
                   config=dict(feature_dim=head.feature_dim, objective=head.objective,
                               hidden=head.hidden, min_std=head.min_std),
                   action_stats=head.normalizer.metadata,
                   calibration_metadata=head.calibration_metadata,
                   state_dict={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                   **metadata)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_native_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("schema") != "native-chunk-student-v1"
            or payload.get("action_space") != ACTION_SPACE or payload.get("chunk_steps") != CHUNK
            or payload.get("native_gripper") != {"close": 1, "open": -1}
            or not payload.get("encoder_manifest")):
        raise ValueError("Incompatible native student checkpoint")
    calibration = dict(mean=payload["state_dict"]["feature_mean"],
                       scale=payload["state_dict"]["feature_scale"],
                       metadata=payload["calibration_metadata"])
    head = NativeChunkHead(**payload["config"], action_stats=payload["action_stats"],
                           calibration=calibration)
    head.load_state_dict(payload["state_dict"], strict=True)
    return head.eval(), payload
