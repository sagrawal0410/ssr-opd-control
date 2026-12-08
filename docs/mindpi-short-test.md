# MindPI → base-VLM student: short native LIBERO learning test

**The distributional NLL student improved from 0/2 to 2/2 successes on layouts excluded from its training, with zero teacher calls during execution.** MSE improved from 0/2 to 1/2. The result repeated after collecting two fresh MindPI demonstrations and fitting new students. This is a short demonstration-distillation result, not an on-policy gain or a statistically significant benchmark.

[Watch the final before/after comparison on layout 5011](assets/mindpi-short-test/replication/before-after.mp4). The comparison uses the same initial layout and camera; the shorter successful clip holds its final frame. Original two-camera videos are preserved: [before](assets/mindpi-short-test/replication/nll-before-5011.mp4), [after](assets/mindpi-short-test/replication/nll-after-5011.mp4).

## Two-demo replication

MindPI completed fresh TRAIN seeds 5000 and 5001 at native steps 124 and 125, providing 16 observations and 32 independently sampled action chunks. New MSE/NLL heads used the same fixed 2,000-update recipe, with calibration computed only from these TRAIN observations. Both students then solved both TRAIN starts without assistance.

| Student | TRAIN after | Test before → after | Successful test steps |
|---|---:|---:|---|
| MSE | 2/2 | 0/2 → 1/2 | 141; the other episode failed at 280 |
| Distributional NLL | 2/2 | 0/2 → 2/2 | 126 on each layout |

Test seeds 5010/5011 were reused from the earlier short check below, so this is a descriptive replication rather than an independent confirmatory test. The recipe was unchanged; test observations supplied no training labels. Cached/live features and predicted actions matched exactly on the checked inputs. Median student decision latency was about 40–43 ms on the RTX 4090. The teacher job completed and the local GPU had no compute processes at closeout; no Modal spend or long training run was used.

[Full replication outcomes and hashes](assets/mindpi-short-test/replication/results.json) · [MSE checkpoint](assets/mindpi-short-test/replication/mse-after.pt) · [NLL checkpoint](assets/mindpi-short-test/replication/nll-after.pt). Matching before-checkpoints, checked start pools and fitting measurements are in the same directory.

## Earlier one-demo check on two new layouts

The recipe was fixed using the TRAIN capacity check before evaluating generated seeds 5010 and 5011. Neither layout supplied training observations or teacher labels for these checkpoints.

| Student | Before training | After 2,000 updates | Successful native steps |
|---|---:|---:|---|
| MSE | 0/2 | 1/2 | 135 (seed 5010); seed 5011 failed at 280 |
| Distributional NLL | 0/2 | 2/2 | 136 and 133 |

Every episode used the student alone. This small diagnostic establishes transfer beyond the demonstrated start, but cannot establish broad generalization or NLL superiority. These layouts are now observed development data for any later comparisons. [Exact outcomes](assets/mindpi-short-test/unseen-results.json).

## Training-start capacity check

The task is LIBERO Object1: pick up the cream cheese box and place it in the basket, using generated scene seed **2000** (pool row / trial **1000**). These observations originally qualified the teacher and were explicitly reused only for this isolated capacity diagnostic. They remain excluded from the primary training experiment.

| Student | Updates | Native outcome | Steps | Teacher calls |
|---|---:|---|---:|---:|
| Untrained MSE head | 0 | Failure | 280 | 0 |
| MSE | 400 | Failure | 280 | 0 |
| **MSE** | **2,000** | **Success** | **125** | **0** |
| Untrained NLL head | 0 | Failure | 280 | 0 |
| **Distributional NLL** | **2,000** | **Success** | **125** | **0** |

[Watch untrained MSE](assets/mindpi-short-test/before-untrained.mp4) · [Watch trained MSE](assets/mindpi-short-test/after-mindpi-capacity.mp4) · [Watch trained NLL](assets/mindpi-short-test/after-mindpi-nll-capacity.mp4)

## What was trained

The teacher is [MindPI's released LIBERO-finetuned VLA](https://huggingface.co/EmberNoWeither/MindPI_OXEMix_LIBERO_Finetuned), built on Qwen3-VL-4B. The student uses the frozen **507,482,304-parameter SmolVLM2-500M base VLM**, two camera views, task language and measured robot proprioception. Only its new native action head is trained: **351,984 parameters for MSE**, **391,458 for NLL**.

The initial capacity check used **eight teacher-visited observations**, each with **two independently sampled 16-step action chunks**; the replication used 16 observations from two separate demonstrations. MSE uses the executed first draw with normalized arm MSE and gripper BCE. NLL uses both draws to fit a two-component Gaussian/Bernoulli distribution over the whole chunk. Both execute one coherent native chunk at a time; NLL selects the highest-weight component. Full forecast labels are preserved when successful execution terminates before the chunk ends.

Both fits start fresh with seed 7, the same fixed diagnostic TRAIN feature calibration, hidden width 128, AdamW (`lr=3e-4`, `weight_decay=1e-2`) and 2,000 updates. The CPU fit checks took approximately **2.6 seconds for MSE** and **3.2 seconds for NLL**, using two CPU threads. Vision encoding and student rollouts used the local RTX 4090.

## What this establishes

Replaying MindPI's saved native actions on the RTX 4090 reproduced success at the same step 125. The strict cross-host state check retained a jaw-position discrepancy up to 0.015 mm (above its 0.001 mm tolerance); arm-position error stayed below 0.001 mm and all step outcomes agreed. Re-encoding identical archived inputs produced exactly the same features. These checks and their limits are preserved in the [replay receipt](assets/mindpi-short-test/teacher-replay.json) and [feature receipt](assets/mindpi-short-test/feature-parity.json).

The native action pipeline can transfer this demonstrated behavior to a base-VLM student and execute it without teacher assistance. The preserved 400-update failure matters: its normalized arm fitting RMSE was **0.03275**, versus **0.00305** after 2,000 updates; small action errors had accumulated despite correct gripper labels. NLL's final RMSE against the first draw was **0.00570**. These are fitting diagnostics, not substitutes for closed-loop success.

**This is distributional demonstration initialization, not OPD improvement:** no labels here came from student-visited correction states. The one-start capacity result and two-layout diagnostic do not establish statistical significance or an advantage of NLL over MSE. MindPI itself was trained on LIBERO. Subsequent own-policy corrections must be tested and reported separately.

## Artifacts

[Compact results and source receipts](assets/mindpi-short-test/capacity-results.json) include native outcomes, training measurements, exact model pins and checkpoint hashes. Loadable head checkpoints contain action statistics, feature calibration and the complete encoder manifest:

- [MSE before](assets/mindpi-short-test/checkpoints/mse-before.pt) / [MSE after](assets/mindpi-short-test/checkpoints/mse-after2000.pt)
- [NLL before](assets/mindpi-short-test/checkpoints/nll-before.pt) / [NLL after](assets/mindpi-short-test/checkpoints/nll-after2000.pt)

Use `load_native_checkpoint()` from `src/ssr_opd/native_chunk.py`; the live encoder manifest must match exactly. The encoder weights and simulator start pools are separate dependencies, not bundled into these small head checkpoints. `scripts/native_vlm_rollout.py` provides teacher-free native evaluation.
