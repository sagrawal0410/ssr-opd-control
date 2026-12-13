<div align="center">

# Act on the Fly

**Distributional on-policy distillation for robot control**

Shaurya Agrawal · Suraj Reddy · Humaid Alhuthali<br>
MIT 6.5940 · TinyML

[**Watch the 90-second demo**][film] &nbsp; · &nbsp; [Run on CPU](#quickstart) &nbsp; · &nbsp; [Results](#results) &nbsp; · &nbsp; [Poster figures](docs/poster/README.md) &nbsp; · &nbsp; [Documentation](docs/README.md)

[![A LIBERO robot picks up the cream cheese box and places it in the basket. Left, scene camera. Right, wrist camera.](docs/demo/rollout.gif)][film]

*The student completes the task on its own. Both cameras show the same rollout.*

</div>

Can a robot learn from the moments when its own grasp goes wrong? We start with two teacher demonstrations, then let the student practice in LIBERO. After a failed attempt, we use Laplace uncertainty to decide whether to request a full demonstration or corrections at states the student visited.

We keep the vision-language encoder frozen and train small action heads on sampled teacher actions. A candidate replaces the deployed head only if it solves at least **two more of the same 20 validation starts**.

## Quickstart

With [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, paste this command into a macOS or Linux terminal. The first run downloads CPU dependencies. No GPU, API keys or teacher service are required.

```bash
git clone --depth 1 https://github.com/sagrawal0410/ssr-opd-control.git && cd ssr-opd-control && UV_HTTP_TIMEOUT=300 uv run --locked scripts/run_public_experiment.py
```

Already cloned? Run **`uv run --locked scripts/run_public_experiment.py`** at the repository root.

- **Report results.** Open `results/public-experiment/published/README.md` for Tables 1 and 2, PEAR learning curves, teacher recovery, scheduling and replay storage. The script recomputes successes from recorded LIBERO episodes and checks the original timing logs.
- **Fresh training.** The command fits and reloads **26 action heads** on CPU from stored features and teacher samples. That includes four MindPI student policies for each of five tasks. `results/public-experiment/results.json` contains the new fit metrics and checkpoint paths.

New closed-loop trials require LIBERO and a compatible GPU. The [reproduction guide](docs/public-experiment.md) explains what each command measures.

| Other ways to explore | From the repository root |
|---|---|
| Recompute report tables and a chart with Python 3.10+ alone | `python3 scripts/reproduce_results.py` |
| Replay the PEAR session with six robot clips | `python3 scripts/present_demo.py` |
| Run [1,000 new student episodes](docs/public-experiment.md#fresh-libero-evaluation) on a prepared CUDA machine | `python scripts/run_public_libero.py` |

## Results

### PEAR · Can the student improve after a missed grasp?

On the cream cheese task, the 2.2B student went from **5 to 17 successes in 20 starts** over two rounds. The final head trained on 18 demonstration states and six corrections. PEAR supplied a smaller share of practice actions in round two, falling from 33% to 13%.

| Student | Training states | Validation | Development |
|---|---:|---:|---:|
| Two demonstrations | 18 | 5/20 | 5/20 |
| Round 1 | 21 | 11/20 | 13/20 |
| Round 2 | 24 | 14/20 | **17/20** |

Validation determined which head to deploy. The development starts had been used in earlier experiments. [PEAR results and deployment decisions](docs/full-system-4090-results.md)

### MindPI · How should we spend the next label?

We tested five tasks across LIBERO Object, Spatial and Goal. Each task had its own head. The 2.2B student acted unassisted on 50 fresh layouts per task.

| Training data | Successes | Rate |
|---|---:|---:|
| Two demonstrations per task | 22/250 | 8.8% |
| Additional demonstrations, uniform replay | 121/250 | 48.4% |
| Demonstrations + distributional OPD | **128/250** | **51.2%** |
| Additional demonstrations, weighted replay | 148/250 | 59.2% |

At the same label budget, corrections beat uniform demonstration replay by seven successes. Changing how often the student replayed demonstrations reversed the ranking. [Task breakdown](docs/mindpi-control-20261211.md) · [Robot clips](docs/demo/paired/README.md) · [Study PDF](docs/assets/mindpi-control-20261211/MindPI-OPD-validation.pdf)

### Scheduling · Can learning fit between decisions?

In a separate RTX 4090 replay test, scheduling reduced the share of decisions over 100 ms from **45.3% to 5.1%** while preserving 90% of the update rate. Inference alone missed 1.9%. [Timing and energy measurements](docs/full-system-4090-results.md#scheduling-and-energy)

---

[![Tests](https://github.com/sagrawal0410/ssr-opd-control/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sagrawal0410/ssr-opd-control/actions/workflows/tests.yml)
&nbsp; [Source guide](src/README.md) · [Scripts](scripts/README.md) · [GPU setup](live_demo/SETUP_LIVE_RUN.md) · [Presenter notes](docs/demo/README.md)

[film]: https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4
