"""Poster learning loop for MindPI's native 16-step LIBERO action chunks.

The caller owns the simulator, teacher queries, and disjoint rollout splits.
Only TRAIN features may enter the posterior, calibration or fit. Gate inputs
are paired closed-loop outcomes, in exactly the same order for every head.
"""
from __future__ import annotations

from math import comb

import numpy as np
import torch
from torch import nn

from ssr_opd.native_chunk import CHUNK, NativeChunkHead, chunk_state_losses


def correction_capacity(n_demo: int, n_corr: int) -> int:
    """Recompute after successful demos arrive, before accepting corrections."""
    if min(n_demo, n_corr) < 0:
        raise ValueError("State counts must be nonnegative")
    return max(0, n_demo // 3 - n_corr)


class _Jitter(nn.Module):
    def forward(self, x):
        # Native current-only encoding ends in the previous gripper command.
        noise = torch.randn_like(x)
        noise[:, -1] = 0
        return x + 0.02 * noise


def fit(x, y, calibration, stats, origins, updates, seed, *, replay_groups=None):
    """Fresh poster candidate, with separate sampling roles for matched controls."""
    x = torch.as_tensor(x, dtype=torch.float32).detach()
    y = torch.as_tensor(y, dtype=torch.float32, device=x.device).detach()
    origins = list(origins)
    if (x.ndim != 2 or len(x) == 0 or not torch.isfinite(x).all()
            or y.shape != (len(x), 2, CHUNK, 7) or len(origins) != len(x)
            or set(origins) - {"demo", "correction"} or updates < 1):
        raise ValueError("Need matching TRAIN features, K=2 chunks, origins and positive updates")
    n_demo = origins.count("demo")
    if n_demo * 4 < 3 * len(x):
        raise ValueError("At least 75% of the actual pool must be demonstration states")
    sampling = origins if replay_groups is None else list(replay_groups)
    if len(sampling) != len(x) or set(sampling) - {"demo", "correction"}:
        raise ValueError("Invalid replay groups")
    weights = x.new_tensor([2.0 if o == "demo" else 1.0 for o in sampling])
    weights /= weights.sum()

    # Do not advance MindPI's separate sampling stream when fitting a candidate.
    devices = [x.device.index] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if x.is_cuda:
            with torch.cuda.device(x.device):
                torch.cuda.manual_seed(seed)
        head = NativeChunkHead(x.shape[1], "nll", stats, calibration, hidden=128).to(x.device)
        labels = head.normalizer.normalize(y)
        # Insert noise after normalization and dropout only after hidden activations.
        # Restore the original trunk before returning for strict native checkpoint I/O.
        trunk = head.trunk
        head.trunk = nn.Sequential(_Jitter(), *trunk[:2], nn.Dropout(0.1),
                                   *trunk[2:], nn.Dropout(0.1))
        opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=1e-5)
        losses = []
        for _ in range(updates):
            idx = torch.multinomial(weights, 16, replacement=True)
            opt.zero_grad(set_to_none=True)
            loss = chunk_state_losses(head(x[idx]), labels[idx], "nll").mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MindPI student loss")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        head.trunk = trunk
    metadata = dict(
        objective="nll", states=len(x), teacher_draws_per_state=2, demos=n_demo,
        corrections=len(x) - n_demo, demo_share=n_demo / len(x), demo_weight_per_state=2.0,
        replay_weights=weights.tolist(), initialized="scratch", optimizer="fresh-AdamW",
        updates=updates, seed=seed, batch_size=16, weight_decay=0.01, lr=3e-4, min_lr=1e-5,
        schedule="cosine", dropout=0.1, input_jitter_std=0.02, grad_clip=5.0,
        jitter_excluded_indices=[x.shape[1] - 1], loss_history=torch.stack(losses).tolist(),
    )
    if replay_groups is not None:
        metadata.update(sampling_rule="same per-slot sampling mass as the OPD pool",
                        unit_weight_slots=[i for i, v in enumerate(sampling) if v == "correction"])
    return head.eval(), metadata


@torch.no_grad()
def _laplace_scores(head, train_x, query_x):
    """Port common.posterior_from and rank_queries.score('laplace') to native XYZ."""
    head.eval()
    train = torch.as_tensor(train_x).to(head.feature_mean)
    query = torch.as_tensor(query_x).to(head.feature_mean)
    if (head.objective != "nll" or train.ndim != 2 or len(train) == 0 or query.ndim != 2
            or query.shape[1] != head.feature_dim or not torch.isfinite(query).all()):
        raise ValueError("Need an NLL head, its training features and finite query features")
    prediction = head(train)
    # Average XYZ precision over 16 steps, then marginalize the two mixture modes.
    # The conditional Bernoulli gripper has no separate arm branch in this head.
    xyz_precision = prediction["std"][..., :3].square().reciprocal().mean((-2, -1))
    kappa = (prediction["mix_logits"].softmax(-1) * xyz_precision).sum(-1).double().cpu().numpy()

    def phi(x):
        return head.trunk((x - head.feature_mean) / head.feature_scale).double().cpu().numpy()

    basis, visited = phi(train), phi(query)
    # Unit prior. Each labeled state contributes once, regardless of replay or draw count.
    precision = np.eye(head.hidden) + (basis * kappa[:, None]).T @ basis
    scores = np.einsum("nd,dn->n", visited, np.linalg.solve(precision, visited.T))
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite Laplace score")
    return scores


def select(head, train_x, episodes, n_demo, n_corr, max_demos):
    """Rank failed practice episodes. Successful episodes still calibrate quantiles."""
    if not episodes or max_demos < 0 or any(len(e["x"]) == 0 for e in episodes):
        raise ValueError("Need nonempty practice episodes and a nonnegative demo budget")
    seeds = [int(e["seed"]) for e in episodes]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Practice episode seeds must be distinct")
    visits = [e["x"] for e in episodes]
    scores = _laplace_scores(head, train_x, torch.cat(visits))
    per_episode = np.split(scores, np.cumsum([len(x) for x in visits])[:-1])
    tau_c, tau_d = map(float, np.quantile(scores, [0.88, 0.95]))
    rows = [dict(seed=seed, success=bool(e["success"]), scores=sc.tolist(),
                 top_score=float(sc.max()), n_above_demo=int((sc > tau_d).sum()))
            for seed, e, sc in zip(seeds, episodes, per_episode)]
    eligible = [r for r in rows if not r["success"] and r["n_above_demo"]]
    demos = [r["seed"] for r in sorted(eligible, key=lambda r: -r["top_score"])[:max_demos]]
    remaining = [sc for seed, sc in zip(seeds, per_episode) if seed not in demos]
    tau_rem = float(np.quantile(np.concatenate(remaining), 0.88)) if remaining else tau_c

    picks = []
    for row, sc in zip(rows, per_episode):
        if row["success"] or row["seed"] in demos:
            continue
        chosen = []
        for i in np.argsort(-sc):
            if len(chosen) == 3 or sc[i] <= tau_rem:
                break
            if all(abs(i - j) >= 2 for j in chosen):
                chosen.append(i)
                picks.append(dict(seed=row["seed"], turn=int(i), score=float(sc[i])))
    picks.sort(key=lambda p: -p["score"])
    # Same ten-state estimate used by tier_requests.py, rechecked on actual data by fit().
    expected = n_demo + 10 * len(demos)
    cap = correction_capacity(expected, n_corr)
    return dict(
        demos=demos, corrections=picks[:cap], episodes=rows,
        thresholds=dict(tau_corr=tau_c, tau_corr_remaining=tau_rem, tau_demo=tau_d,
                        corr_q=0.88, demo_q=0.95, n_states=len(scores)),
        budget=dict(pool_demo_states=n_demo, pool_corrections=n_corr, demo_share_target=0.75,
                    expected_demo_states_after=expected, correction_cap=cap,
                    eligible_corrections=len(picks), corrections_requested=min(len(picks), cap)),
    )


def gate(current, candidates):
    """Deploy only the best head with ≥2 extra successes across 20 paired starts.

    Gained/lost indices are zero-based offsets into the caller's ordered gate seeds.
    The one-sided exact McNemar value is descriptive and never controls promotion.
    """
    if not candidates or any(len(v) != 20 or not all(isinstance(b, (bool, np.bool_)) for b in v)
                             for v in [current, *candidates.values()]):
        raise ValueError("Require 20 paired boolean gate outcomes for each evaluated head")
    rows = []
    for name, outcomes in candidates.items():
        gained = [i for i in range(20) if outcomes[i] and not current[i]]
        lost = [i for i in range(20) if current[i] and not outcomes[i]]
        n = len(gained) + len(lost)
        p = sum(comb(n, k) for k in range(len(gained), n + 1)) / 2**n
        rows.append(dict(candidate=name, starts=20, current=int(sum(current)),
                         successes=int(sum(outcomes)), gained=gained, lost=lost,
                         mcnemar_one_sided_p=p))
    best = max(rows, key=lambda r: r["successes"])
    deploy = best["successes"] >= best["current"] + 2
    return dict(rule="deploy best iff gate successes >= current + 2", deploy=deploy,
                chosen=best["candidate"] if deploy else None, candidates=rows)
