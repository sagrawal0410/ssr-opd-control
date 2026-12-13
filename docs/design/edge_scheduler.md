# Scheduler quickstart

The [scheduler package](../../src/edge_scheduler/) models how much training can fit between control decisions. The CPU example below uses simulated costs and a synthetic student. For the measured desktop results, see the [RTX 4090 replay test](../full-system-4090-results.md#scheduling-and-energy).

## Run on CPU

From the repository root, use [uv](https://docs.astral.sh/uv/) to install the locked dependencies and run the scheduler.

```bash
uv run --locked python -m edge_scheduler.cli smoke
uv run --locked python -m edge_scheduler.cli costs
uv run --locked python -m edge_scheduler.cli compare --policies main oracle_value --seeds 0 1 2 --no-events
```

To reproduce the mock comparison and training budget sweep, run these two commands.

```bash
uv run --locked scripts/run_experiments.py --seeds 0 1 2 --out runs/exp
uv run --locked scripts/plot_results.py --input runs/exp --output results
```

## Profile a surrogate on CUDA

On a machine with a compatible CUDA build of PyTorch, run the profiler with the same Python interpreter used for the comparison.

```bash
python -m edge_scheduler.cli profile --config configs/gpu.yaml --output runs/profile.json \
    --hidden 2048 --layers 4 --chunk-tokens 56 --vocab 256
python -m edge_scheduler.cli compare --config configs/gpu.yaml \
    --set cost_model.source=profile profile_path=runs/profile.json --no-events
```

## How the scheduler works

Each loop iteration of the single GPU owner, in order:

1. Run any ready inference. It always wins and is never gated.
2. Promote a validated shadow head, at a safe point between ops.
3. Run the current job's next **atomic** op: one probe, or one optimizer step. It must pass the
   `ResourceGate`: `now + C_ub + guard < next_release`, memory headroom, token-bucket budget,
   telemetry and thermal checks, and a closed circuit breaker.
4. At an inference-window start, plan a new job.

Policies sit behind one interface:
- **Baselines:** `offline_only`, `fixed_frequency`, `idle_only`, `uncertainty_priority`, `error_priority`.
- **`value_aware`:** a hierarchical-EMA estimate of the measured, paired probe-loss improvement per
  (strategy, cluster, batch, steps). It scores `H·Ĝ − λ_F·F̂ − λ_t·Ĉ` and can SKIP.
- **Analysis and ablations:** `oracle_value` (mock-only upper bound) and the 2×2 timing × data ablations
  `fixed_uniform`, `fixed_value`, `adaptive_uniform`, `adaptive_value`.

Every op emits structured JSONL events; summaries report p50/p95/p99 end-to-end latency, miss
fraction, training/probe GPU-s, admissions by reason, promotions, and estimator MAE / Spearman.

Design decisions, spec deviations and limitations: [`scheduler_design.md`](scheduler_design.md).

## Current mock results

**Engineering test only. Not robot task success.** Setup:
- 3 paired seeds, 900 s virtual deployment
- proxy RTX 5090 costs, forward-KL with K=4 teacher samples
- 10 Hz inference with an 80 ms deadline
- training budget of 6 s of GPU time per minute (train + probes)

Reproduce with `scripts/run_experiments.py` + `scripts/plot_results.py`.

| policy | final eval loss ↓ | time-avg eval ↓ | GPU-s (train+probe) | deadline misses |
|---|---|---|---|---|
| offline_only | 1.000 | 1.000 | 0 | 0 |
| fixed_frequency (balanced) | 0.565 ± 0.004 | 0.745 | 90.2 | 0 |
| idle_only (balanced) | 0.565 ± 0.003 | 0.745 | 90.3 | 0 |
| uncertainty_priority | 0.709 ± 0.002 | 0.841 | 90.3 | 0 |
| error_priority | 0.707 ± 0.002 | 0.821 | 90.3 | 0 |
| **value_aware** (λ=1e-6) | 0.590 ± 0.046 | 0.750 | 82.6 | 0 |
| value_aware (λ=0) | 0.577 ± 0.037 | 0.733 | 83.5 | 0 |
| oracle_value (analysis bound) | 0.507 ± 0.002 | 0.707 | 90.3 | 0 |

± = 95% CI over seeds. Full tables: `runs/exp/comparison.md` (incl. 2×2 ablations) and `runs/exp/sweep.md`.
Plots: `results/learning_curves.png`, `results/lambda_pareto.png`.

What the mock shows so far:
- **Deadlines held.** No misses in any run. p99 end-to-end latency is 27 ms against an 80 ms deadline, and an
  inference never waited behind more than one atomic op.
- **`value_aware` ties the strong balanced baselines and uses ~8% less compute, but it does not beat them yet.**
  It also has high seed variance.
- **It clearly beats error/uncertainty-priority**, which chase the high-floor (plateau) cluster.
- **The oracle shows real headroom.** The bottleneck is estimator signal: per-job realized gain is about 0.0016,
  against probe noise of about 0.002, so prediction-vs-outcome Spearman is only about 0.2.
- **Probes cost 25–30% of training compute.** Cheaper or less frequent probing is the obvious next lever.
- **λ_time traces a compute/learning Pareto curve.** Report the curve, not a single tuned point.

## Adapting the prototype to a new policy

1. Implement `opd_control` stubs (student `act`/`action_logprobs`, teacher client, losses).
2. Wrap them as `StudentInferenceAdapter` / `StudentTrainerAdapter` / `ProbeAdapter` and build a
   `CallableGpuExecutor` (`src/edge_scheduler/adapters.py`) with `sync=torch_cuda_sync()`.
3. Feed observations and teacher labels through `LiveDriver` (thread-safe). Its `should_query`
   callback is the handoff's teacher-query rule. Keep that rule fixed across scheduler baselines.
4. Use `SchedulerRuntime(..., clock=MonotonicClock())`, `rt.profile.load_json("runs/profile.json")`,
   `rt.offline_initial_probe()`, `rt.attach_driver(...)`, `rt.run()`.

[Source map](../../src/README.md) · [Design and tests](scheduler_design.md) · [LIBERO experiments](../README.md)
