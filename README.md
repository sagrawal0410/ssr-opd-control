<div align="center">

# Act on the Fly

**On-policy distillation for adaptive teacher–student robot control**

Shaurya Agrawal · Suraj Reddy · Humaid Alhuthali<br>
Massachusetts Institute of Technology · 6.5940 TinyML

[**Watch the 90-second demo**](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4) &nbsp; · &nbsp; [Results PDF](docs/assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) &nbsp; · &nbsp; [Documentation](docs/README.md) &nbsp; · &nbsp; [Poster figures](docs/poster/README.md)

[![Student placing the cream cheese box into a basket in LIBERO, scene and wrist views](docs/demo/rollout.gif)](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4)

*One policy, two cameras. The deployed student completes the LIBERO task without teacher calls.*

</div>

## Try it on a laptop

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run the following from a terminal.

```bash
git clone --depth 1 https://github.com/sagrawal0410/ssr-opd-control.git
cd ssr-opd-control
uv run scripts/run_public_experiment.py
```

This command **rebuilds the published tables and chart** from recorded episodes, then **trains and evaluates three action heads** on CPU using frozen SmolVLM2-500M features. The fresh fits measure action prediction on 20 separate observations. Find the checkpoints, scores and published comparison in `results/public-experiment/`. The first run installs PyTorch and other dependencies. No GPU, credentials or teacher requests are required.

| To explore | Command |
|---|---|
| Recorded poster dashboard with six clips | `python3 scripts/present_demo.py` |
| Live training with a pause before each fit | `uv run scripts/run_public_experiment.py --present` |
| Results and plots only, standard library | `python3 scripts/reproduce_results.py` |

[Experiment guide](docs/public-experiment.md) · [Presenter notes](docs/demo/README.md) · [Download video](https://raw.githubusercontent.com/sagrawal0410/ssr-opd-control/9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4) · [All scripts](scripts/README.md)

## How it works

A vision-language model observes the scene and a small action head controls the robot. After practice, the system uses Laplace uncertainty to request demonstrations or corrections from a teacher. It fits candidate heads to sampled teacher actions and switches only when the best candidate solves at least two more of the same 20 validation starts. The scheduler fits training work between inference deadlines.

## Results

**Robot learning.** We tested the SmolVLM2-2.2B student with a separate head for each of five LIBERO tasks. All policies acted unassisted on the same 250 fresh starts. The teacher was MindPI, a Qwen3-VL-4B robot policy.

| Training data | Successes | Success rate |
|---|---:|---:|
| Two demonstrations per task | 22 / 250 | 8.8% |
| Additional demonstrations | 121 / 250 | 48.4% |
| Demonstrations and student-state corrections | 128 / 250 | 51.2% |

The student improved, but the matched-budget comparison did not establish a clear advantage for corrections. The difference was **+2.8 percentage points** (95% interval −5.2 to +10.8). Changing the replay weights reversed the ranking. [Full study and controls](docs/mindpi-control-20261211.md)

**Real-time scheduling.** On a desktop RTX 4090, ResourceGate reduced 100 ms deadline misses from **45.3% to 5.1%** while retaining 90% of the unscheduled GPU update rate. Inference alone missed 1.9%. This separate test replayed recorded observations and PEAR response times. [System measurements](docs/full-system-4090-results.md)

[![Tests](https://github.com/sagrawal0410/ssr-opd-control/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sagrawal0410/ssr-opd-control/actions/workflows/tests.yml)
&nbsp; [GPU setup](live_demo/SETUP_LIVE_RUN.md) · [Implementation and data](docs/README.md) · [Experiment archive](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82)
