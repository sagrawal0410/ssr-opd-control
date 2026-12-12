# Act on the Fly

[![Tests](https://github.com/sagrawal0410/ssr-opd-control/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sagrawal0410/ssr-opd-control/actions/workflows/tests.yml)
&nbsp; MIT 6.5940 · TinyML · LIBERO robot simulation

**Can a robot improve from its own mistakes while sharing one GPU between control and training?** A frozen vision-language model encodes the scene. The student acts, a teacher labels uncertain decisions, and a new action head earns deployment by solving more simulated episodes.

[![Watch the 75-second Act on the Fly demo with student rollouts in LIBERO](docs/demo/preview.jpg)](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4)

**[Watch the 75-second demo](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4)** · [Download MP4](https://raw.githubusercontent.com/sagrawal0410/ssr-opd-control/4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4) · [Results PDF](docs/assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) · [Presenter guide](docs/demo/README.md)

## Run the experiment on a laptop

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following commands. The first run downloads Python dependencies including PyTorch. The data ships with the repository. No GPU, credentials, cloud services or model downloads are needed.

```bash
git clone --depth 1 https://github.com/sagrawal0410/ssr-opd-control.git
cd ssr-opd-control
uv run scripts/run_public_experiment.py
```

The command runs two separate checks.

1. **Rebuild the published results.** Recompute the five-task MindPI tables and paired comparisons from archived outcomes, validate the PEAR poster scores, and draw the comparison chart. These episode scores come from the recorded 2.2B runs. The laptop fits measure action prediction.
2. **Train from recorded observations.** Fit, reload and score three SmolVLM2-500M action heads using frozen features and PEAR labels. Compare more demonstrations against corrections at 32 states and 56 teacher draws each. Inspect XYZ error and gripper agreement on 20 other observations. [Training recipe and expected output](docs/public-experiment.md)

Open `results/public-experiment/` for the three checkpoints and `results.json`. The `published/` subfolder contains `README.md`, `comparison.svg` and the published statistics in JSON.

### Replay or present

| Goal | Run from the repository root |
|---|---|
| Present live CPU training, pausing before each fit | `uv run scripts/run_public_experiment.py --present` |
| Explore the recorded poster dashboard with six robot clips | `python3 scripts/present_demo.py` |
| Rebuild only the tables and chart in `results/reproduced/` | `python3 scripts/reproduce_results.py` |
| Render the video from the source clips and logs | `uv run scripts/render_project_demo.py` |

The dashboard and table scripts work offline with Python 3.11+ and the standard library. The dashboard binds to localhost. Use **Ctrl+C** to stop it. For a new robot session, follow the [live hardware guide](live_demo/SETUP_LIVE_RUN.md). It requires LIBERO, model weights and a separate teacher GPU.

## What we measured

**Learning.** In the five-task MindPI study, we scored each frozen student without teacher assistance on the same 50 fresh starts per task. Each task had a separate head on SmolVLM2-2.2B.

| Policy | Successful episodes | Rate |
|---|---:|---:|
| Two demonstrations per task | 22 / 250 | 8.8% |
| More demonstrations only | 121 / 250 | 48.4% |
| Demonstrations + on-policy distillation (OPD) | 128 / 250 | 51.2% |

At equal training-label budgets, the difference was **+2.8 percentage points** (95% interval −5.2 to +10.8). The full loop improved the student. We found no clear advantage for corrections over extra demonstrations. Matching the replay weights changed the ranking, with the demo control winning 148/250. [Full comparison and ablations](docs/mindpi-control-20261211.md) · [Episode data](docs/assets/mindpi-control-20261211/fresh-250.csv)

**Scheduling.** In a separate desktop RTX 4090 replay test, ResourceGate reduced the share of decisions exceeding 100 ms from **45.3% to 5.1%** while retaining 90% of the unscheduled GPU update rate. Inference alone missed 1.9%. The test replayed observations and teacher delays. [Poster measurements](docs/full-system-4090-results.md)

## How the system works

- **Collect.** Rank student decisions by Laplace uncertainty. Request full demonstrations after selected failures or ask for actions at uncertain student states. The student keeps control during its episode.
- **Learn.** Mix demonstrations with student-state labels. Minimize the negative log likelihood of teacher samples under the student action distribution, a sample estimate of forward-KL distillation.
- **Deploy.** Evaluate candidates on 20 gate starts. Switch only if the best candidate solves at least two more starts than the active head. Report student success separately.
- **Schedule.** Admit training work between deadlines and swap heads at action boundaries. [System design](docs/full-system-4090.md) · [Scheduler code](edge_scheduler/)

## Reproduce the larger studies

| Study | Setup and evidence |
|---|---|
| Original poster with PEAR-27B | [Run plan](docs/full-system-4090.md) · [Measurements](docs/full-system-4090-results.md) · [Rehearsal](docs/live-demo-rehearsal-20261203.md) |
| MindPI with a Qwen3-VL-4B backbone | [Five tasks and two deployment rounds](docs/mindpi-poster-20261211.md) · [Matched controls](docs/mindpi-control-20261211.md#reproduction-and-data-files) |
| Development history | [Earlier experiments, limits and failed runs](docs/experiment-log.md) |

The full runs require their documented simulator environments, checkpoints and data archives. The public CPU run uses only committed inputs. For development, use `uv sync --locked --python 3.11 --extra dev --extra vlm` and `uv run --extra dev --extra vlm python -m pytest -q`. [CI](.github/workflows/tests.yml) also checks the public commands and tracks historical Ruff findings by file and rule.
