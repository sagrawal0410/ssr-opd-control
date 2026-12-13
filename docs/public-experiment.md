# Reproduce Act on the Fly

[Project home](../README.md) · [Recorded demo](demo/README.md) · [Data index](assets/README.md)

From the repository root, run the command in the report with [uv](https://docs.astral.sh/uv/getting-started/installation/). The checked-in script lock pins the CPU dependencies.

```bash
uv run --locked scripts/run_public_experiment.py
```

The first run needs internet access to install Python dependencies, including PyTorch. With those dependencies cached, add `--offline` after `uv run`. For a slow connection use `UV_HTTP_TIMEOUT=300 uv run --locked scripts/run_public_experiment.py` on macOS or Linux. The full CPU run needs neither API keys nor robot model downloads.

## Check the output

All paths below are under `results/public-experiment/`. Use `--out results/another-run` to keep previous files separate. An existing report with different contents is protected against overwriting.

| File or folder | Contents |
|---|---|
| `published/README.md` | Report tables, paired outcomes, learning curves, teacher calls, recovery timing and scheduling |
| `published/comparison.svg` | Comparison of training strategies on the same 250 starts |
| `published/results.json` | Counts, per-task results, deployment decisions, storage and paired statistics |
| `results.json` | Metrics, optimizer steps and checkpoint paths for newly fitted heads |
| `*.pt`, `compression/`, `mindpi/` | Three 500M PEAR heads, three 2.2B compression heads and twenty MindPI heads |

### Comparing with the report

| Report item | Expected outcome | Source |
|---|---|---|
| PEAR cream cheese | 5 → 13 → 17 of 20 development starts, 26 s fitting over 78 min | [Deployment records](assets/full-system-4090/live/) |
| ResourceGate | 340 → 38 late decisions in 750, 90% of update throughput | [RTX 4090 measurements](assets/full-system-4090/stress/stress_summary.json) |
| MindPI Table 1 | 22 initial, 121 uniform demos, 148 weighted demos, 128 OPD and 246 teacher successes out of 250 | [Five-task study](mindpi-control-20261211.md) |
| MindPI Table 2 | NLL 54 → 75 versus 67 from extra demos. MSE 55 → 57 versus 58, each out of 100 | [500M comparison](mindpi-control-20261211.md#separate-500m-check) |

The [analysis](../scripts/reproduce_results.py) recomputes student successes from recorded outcomes, checks the deployment rule and recovers durations from timestamps. Hardware percentiles and throughput come from the original stress-test summaries. For these results alone, run `python3 scripts/reproduce_results.py` with Python 3.10+ and open `results/reproduced/README.md`. This path uses only the standard library.

### What trains on this computer?

The default run performs 20,000 optimizer steps with frozen vision features. It saves and reloads each head. CPU kernels and random number generators can differ from the original CUDA run, so freshly trained weights and losses can vary. The success columns always come from the archived robot trials.

- **PEAR, 500M.** Three fits use 400 updates each and a separate 20-observation evaluation pool. [Details below](#the-500m-pear-experiment).
- **PEAR, 2.2B.** The [compression experiment](../scripts/report_compression.py) reconstructs FP32, FP16 and INT8 replay features from 32 demonstration states. It checks the storage cost and refits the three heads with 400 updates each. Expect 27.46, 15.31 and 9.24 MiB per 1,000 states.
- **MindPI, 2.2B.** The [five-task runner](../scripts/public_mindpi.py) fits the initial, uniform-demo, weighted-demo and distributional OPD heads using the original [selected recipes](assets/mindpi-control-20261211/policies.json). It reuses the recorded gate choices, training rows, seeds and update counts. Its NLL values measure training fit. These 20 heads account for 17,600 updates.

The [training archive](assets/mindpi-control-20261211/train.npz) contains 299 training rows and 57 substitute demonstration rows. Each row has 3,595 input features and two 16-step action chunks. The loader verifies the [checksum and encoder metadata](assets/mindpi-control-20261211/train.json), calibrates on the two initial demonstrations per task, and applies the [published substitutions](assets/mindpi-control-20261211/plan.json) in place. Each task uses the prefix selected by its original gate. Uniform and weighted controls use identical substitute rows before selection. Only their sampling probabilities differ.

## Present it live

```bash
uv run scripts/run_public_experiment.py --present
```

The terminal first rebuilds the published tables from recorded episodes. Then press **Enter** once per fit. As the optimizer runs, the terminal shows completed CPU updates and prints scores after reloading each trained checkpoint.

1. **Warm start.** Show what the student predicts after two demonstrations.
2. **More demos.** Add 14 states from a third teacher demonstration.
3. **Corrections.** Spend those same 14 labels on states visited by the student instead. Read the signed changes in XYZ error and gripper agreement against the more-demos fit.

The presentation runs just the three 500M fits. Use `--quick` for the same shorter run without pauses or `--updates 10 --out results/smoke` for a short installation check. All modes first rebuild the recorded comparisons.

## The 500M PEAR experiment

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

## Fresh LIBERO evaluation

On a prepared Linux CUDA machine, the following command refits the four Table 1 student heads for each task and runs **1,000 new episodes**. It uses the stored training samples and original gate choices. It needs no teacher service. It does not repeat teacher data collection, the teacher column or the RTX 4090 stress test.

```bash
python scripts/run_public_libero.py
```

Use the student interpreter and the [recorded MindPI runtime](assets/mindpi-control-20261211/train.json). The CPU environment above is separate. The tested study used PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, Transformers 4.57.6, tokenizers 0.22.2, Pillow 13.0.0 and NumPy 2.4.6. The repository root should contain the following local dependencies.

| Path | Required resource |
|---|---|
| `external/smolvlm2-2.2b-be92141c` | [SmolVLM2-2.2B-Instruct at the pinned revision](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/tree/be92141c8d0ceb98596a923c308ac2bbb4a7c466) with Hugging Face snapshot metadata |
| `external/pear` | [PEAR simulator wrapper](https://github.com/mit-han-lab/pear/tree/31fd1cf2052c6fc989579ee77c8046d47fc0a5eb) |
| `external/pear-work/envs/libero/bin/python` | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) and the Mesa renderer installed by the PEAR simulator setup |

The [runner](../scripts/run_public_libero.py) checks the five [layout arrays](assets/mindpi-control-20261211/layouts/) and compares the first camera and state inputs on each task before fitting. It checks all initial inputs again during scoring. Different renderer versions can change pixels, in which case it stops. It reports fresh counts alongside the archived counts in `results/public-libero/results.json`. Use `--workers 1` to limit simulator concurrency and a new `--out` directory for each run.

The [original PEAR protocol](full-system-4090.md) and [MindPI collection instructions](mindpi-poster-20261211.md#reproducing-the-run) cover fresh teacher queries and selection experiments. Those require additional model weights and runtime setup.
