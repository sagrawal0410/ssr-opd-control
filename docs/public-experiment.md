# Train three robot action heads on a laptop

Does adding student-state corrections predict the teacher's actions better than adding the same number of demonstration labels? Run the small PEAR experiment on CPU using the recorded LIBERO cream cheese task.

From the repository root, use [uv](https://docs.astral.sh/uv/) with Python 3.11 or newer.

```bash
uv run scripts/run_public_experiment.py
```

The first run installs Python dependencies, including PyTorch. No GPU, credentials, simulator, model downloads or teacher requests are needed. With the repository dependencies already installed, use `python scripts/run_public_experiment.py`. For a short installation check, append `--updates 10 --out results/smoke`.

## Present it live

```bash
uv run scripts/run_public_experiment.py --present
```

The terminal first rebuilds the published tables from recorded episodes. Then press **Enter** once per fit. As the optimizer runs, the terminal shows completed CPU updates and prints scores after reloading each trained checkpoint.

1. **Warm start.** Show what the student predicts after two demonstrations.
2. **More demos.** Add 14 states from a third teacher demonstration.
3. **Corrections.** Spend those same 14 labels on states visited by the student instead. Read the signed changes in XYZ error and gripper agreement against the more-demos fit.

The presentation and automated modes run the same code. For an offline presentation, run the automated command once with network access to install dependencies, then use `uv run --offline scripts/run_public_experiment.py --present`.

## What runs

Both modes run [the result reproduction script](../scripts/reproduce_results.py) first. Its `published/` subfolder holds `README.md`, `comparison.svg` and `results.json` for the archived MindPI and PEAR closed-loop studies. These episode counts come from the recorded runs. The laptop performs no new simulations.

The script trains three fresh distributional action heads on [committed SmolVLM2-500M features and PEAR actions](assets/multi-budget-opd/). The inputs come from actual LIBERO rollouts. It calibrates each head on its own training split, fits it for 400 updates, saves it, reloads it and scores it on the same 20 observations.

| Head | Training starts | Training pool | Teacher action draws |
|---|---|---|---:|
| `warm18` | 0, 1 | 18 demonstration states | 28 |
| `demos32` | 0, 1, 3 | Warm set + 14 more demonstration states | 56 |
| `corrections32` | 0, 1, 2, 4, 5 | Warm set + 14 student-visited states labeled by PEAR | 56 |

The two 32-state fits match the number of states and teacher draws. Their additional starts differ. Both sample the original 18 states twice as often in aggregate as the 14 new states. The [training code](../scripts/simple_opd_train.py) uses seed 7 and the original AdamW recipe. The loss averages the negative log likelihood (NLL) over valid PEAR samples within each state, an estimate of the forward-KL training objective up to the teacher entropy. Observations with one sample receive no synthetic second label.

## Reading the output

`results/public-experiment/` contains three portable `.pt` heads and a separate `results.json` with training losses, starts, per-state metrics, means and signed differences. Use `--out` to keep another run in a different directory. A run on macOS with PyTorch 2.15.0 produced the following values. Different PyTorch versions and CPU kernels can change the fitted weights.

| Head | Mean NLL ↓ | XYZ error ↓ | Gripper agreement ↑ |
|---|---:|---:|---:|
| Warm start | −3.29 | 6.20 cm | 87.5% |
| More demos | −3.50 | 6.16 cm | 87.5% |
| Corrections | −4.31 | 5.31 cm | 80.0% |

The [evaluation pool](assets/handoff-rescue-opd/phase5a/500m-pool-features.pt) provides five round-two student observations per start on starts 6–9, with two PEAR samples each. Those starts were excluded from these three fits. They belong to the original study's training split. This is an offline diagnostic on four trajectories. The recorded data collection policy stays fixed throughout the run.

XYZ error measures the Euclidean distance between the head's predicted motion and each teacher motion, in centimeters. Gripper agreement compares close, hold or open. Both average over valid teacher draws and then states. NLL includes the continuous arm density, so negative values are possible.

**Corrections reduced position error by 0.85 cm and lowered gripper agreement by 7.5 percentage points in this run.** Neither metric measures task completion. See the [original closed-loop LIBERO results](assets/multi-budget-opd/README.md) for episode success on starts 30–49. Those evaluations used the original checkpoints. The separate five-task MindPI study uses a different teacher.
