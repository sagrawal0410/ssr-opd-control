# Experiment scripts

[Source map](../src/README.md) · [Study results](../docs/README.md) · [Laptop experiment](../docs/public-experiment.md)

Start in the [repository root](../README.md) with Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv run --locked scripts/run_public_experiment.py
```

The [CPU experiment](../docs/public-experiment.md) rebuilds both report tables and the PEAR system measurements from recorded trials, then fits and reloads 26 action heads. Open `results/public-experiment/published/README.md` for the paper results and `results/public-experiment/results.json` for the fresh fits. Add `--present` for an interactive three-head demonstration.

On a prepared CUDA system, [run fresh LIBERO trials](../docs/public-experiment.md#fresh-libero-evaluation) with `python scripts/run_public_libero.py`.

## Demo and analysis

| Goal | Command | Output |
|---|---|---|
| Explore the poster rehearsal | `python3 scripts/present_demo.py` | Local browser dashboard with six LIBERO clips |
| Recompute the published comparisons only | `python3 scripts/reproduce_results.py` | Tables, JSON and a chart in `results/reproduced/` |
| Rebuild the [demo video](../docs/demo/README.md) | `uv run scripts/render_project_demo.py` | `results/act-on-the-fly.mp4` |

## Full robot experiments

New rollouts require LIBERO, the appropriate weights and the experiment-specific inputs listed in each guide.

| Study | Where to start | Key implementation |
|---|---|---|
| PEAR poster session | [Live setup](../live_demo/SETUP_LIVE_RUN.md) | [Session loop](../live_demo/live_loop.py), [teacher requests](../experiments/real/tier_requests.py), [deployment gate](../experiments/real/gate_decide.py) |
| RTX 4090 scheduling | [Run plan](../docs/full-system-4090.md) | [Stress test](../experiments/real/stress_test.py) with recorded observations and teacher delays |
| MindPI on five tasks | [Prepare the pools and run two rounds](../docs/mindpi-poster-20261211.md#reproducing-the-run) | [Round driver](run_mindpi_poster.py), [Laplace selection and head fitting](mindpi_poster_learning.py), [student rollouts](mindpi_poster_rollouts.py) |
| Matched label budgets | [Controls and evaluation](../docs/mindpi-control-20261211.md#reproduction-and-data-files) | [Demo controls](mindpi_control.py), [policy lock and evaluation](mindpi_control_eval.py), [paired statistics](mindpi_control_stats.py) |

## Diagnostics and earlier work

The `diagnose_*` and `probe_*` scripts investigate individual failure modes. The `bootstrap_pear_*` scripts cover earlier teacher and student checks. [Sandbox experiments](run_experiments.py) use a mock scheduler environment. For the CPU training objective, see [simple_opd_train.py](simple_opd_train.py).
