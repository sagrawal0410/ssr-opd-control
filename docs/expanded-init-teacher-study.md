# Expanded-initialization teacher study

Planning snapshot: 2026-12-06. Experiment: `expanded-init-teacher-20261206-v1`.
The companion [planning manifest](../configs/expanded-init-teacher-study.json) is a specification, not an executable launch config or a record of completed runs. No teacher improvement is established by this plan.

## Decision and current prerequisites

First compare the current PEAR teacher with the released **PEAR-LIBERO-only** checkpoint on new LIBERO initial states. Qualify reset success and recovery usefulness before collecting a large student dataset. Keep the students as base SmolVLM encoders with learned action heads; changing the teacher does not change them into pretrained VLAs.

- **No Modal or other paid cloud allocation.** Free ORCD access has been checked; GPU availability and a compatible serving environment still need verification. An available 80 GB ORCD GPU is the preferred place for full-precision teacher qualification.
- The local RTX 4090 CUDA path was restored on December 7 without restarting the desktop. Use the project interpreter below, which selects matching NVIDIA userspace libraries for each process. System libraries remain mismatched until a convenient reboot; the launcher automatically bypasses the workaround after the loaded kernel changes.
- Use isolated output paths below. Do not overwrite historical results or mix newly generated states into old result directories.
- Do not start full 27B PEAR fine-tuning first. The official recipe is distributed GRPO reinforcement learning, with published runs on 32 nodes of 8 H100s or 4 GB300s. That is a published configuration, not a minimum requirement; a reliable single-4090 training recipe has not been established. The teacher already underwent LIBERO training. [Official training recipe](https://github.com/mit-han-lab/pear/blob/main/examples/models/qwen3_8_27b_pear/train/README.md)

## Fixed teachers and serving controls

| Role | Hugging Face model | Pinned revision |
|---|---|---|
| Existing control | `mit-han-lab/Qwen3.8-27B-PEAR-NVFP4` | `550e58fc944fce57739253a9a880b7615177acc5` |
| Candidate, not verified stronger | `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only` | `63e96d966ad0af83f4eb63b79b94cadb06289bea` |
| Optional precision control | `mit-han-lab/Qwen3.8-27B-PEAR` in BF16 | `65176e435e5fa80a059ebfafaf8215e6ad00a83e` |

The [LIBERO-only release](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only/tree/63e96d966ad0af83f4eb63b79b94cadb06289bea) contains 27.36B parameters and approximately 55.7 GB of BF16/F32 checkpoint files. Full-precision weights alone do not fit the 24 GB 4090. Quantization or CPU offload would be a separate configuration requiring measurement. An 80 GB GPU is a candidate serving target, not a promise that every context/concurrency setting fits.

Comparing LIBERO-only BF16 against generalist NVFP4 changes both training checkpoint and precision. It can identify a better practical teacher, but cannot attribute a gain specifically to LIBERO specialization. Add the optional generalist BF16 arm to isolate that distinction if free capacity permits. Pin serving-library versions, prompts, image transforms and decoder settings; keep the same semantic prompt across arms while applying each checkpoint's own tokenizer/chat template.

## New states and split boundaries

Qualify **Object1, Object0 and Object2**, in that order. These are new-start evaluations of familiar tasks, not unseen-task generalization.

| Pool per task | Proposed generation seeds | Pool-local start IDs | Purpose |
|---|---:|---:|---|
| Train | 1000–1199 | 1000–1199 | Demonstrations and student-visited correction collection |
| Gate | 2000–2049 | 1000–1049 | Teacher qualification, recipe selection and deployment gate |
| Report | 3000–3049 | 1000–1049 | Frozen final comparison, opened only after selection |

**Generation seeds and start IDs are different concepts.** The generator numbers each new pool from start ID 1000; changing its first seed changes the scenes, not those local IDs. Every episode must carry its pool path, task, seed and local ID. Equal IDs in different pools are not evidence of equal scenes or of different scenes.

An existing Object1 train pool is on the 4090 at `/home/suraj-reddy/ssr-opd-control/runs/live-demo-20261203/code/runs/live/fresh-starts/object1.npy`, with metadata in `docs/assets/live-demo-rehearsal-20261203-fresh/receipts/fresh_starts_object1.json`. Verify array shape and its metadata before reuse. Object0/Object2 and all gate/report pools are proposed outputs, not claimed to exist. Before launch, reject overlapping generation seeds within a task and duplicate serialized simulator-state hashes across its splits. Scene generation must reject invalid/colliding placements and confirm reset reproducibility. A new seed alone is not proof of a unique valid scene.

## Stage 1: bounded teacher qualification

Run **five reset episodes per task per teacher**: gate seeds 2000–2004, pool-local IDs 1000–1004. That is 15 reset episodes for each included teacher. Use identical starts and a 280-native-step horizon. Start with one smoke episode before submitting the remaining batch.

Use the existing PEAR action contract and compact-history recipe: `T=0.3`, `medium` reasoning, 12 confirmed transitions, up to 512 prior-reasoning tokens, and one operational sample per request. Keep camera ordering/rotations, centimeter translation deltas, radian rotation deltas, and signed close/open/hold commands unchanged. No privileged object pose enters teacher or student inputs. Preserve capped/invalid episodes as failures rather than silently dropping them from the success denominator.

Then compare teacher continuations from **three genuinely failing Object1 student prefixes** on gate starts. Freeze and replay the same native prefix for every teacher. Record the prefix separately from teacher-controlled recovery; only the takeover boundary is necessarily student-visited. Check native success, cap/invalid frequency, native steps, teacher calls and latency for both reset and recovery tests. Valid JSON alone does not qualify a label.

Choose the practical teacher on these gate results, including failures and time cost. Five episodes per task is a screening batch, not sufficient evidence of statistical superiority. If the candidate does not improve reset/recovery behavior, retain the control and diagnose its failures; do not automatically escalate to a long fine-tune.

## Stage 2: matched student learning runs

After qualification, run the established base-VLM student comparison on training pools: replay-only control, additional teacher demonstrations, DAgger-style MSE using coherent first-draw targets, and distributional sample NLL using two clean teacher draws on student-visited states. Preserve the current stable feature/action normalization and fresh optimizer recipe. Match unique labeled-state budgets, replay weighting and update counts; report actual unique states and teacher requests separately. Use three fitting seeds (7, 11, 23) for the final comparison.

Both student sizes must encode their own features and evaluate on CUDA after the local driver check. If the exact same correction trajectories are reused across backbones, describe the second model's fit as shared-data transfer; it is not that second model's own-policy collection. Collect its own rollouts if claiming own-policy improvement for both models.

Keep report pools unused for training, filtering, model selection or hyperparameter tuning. After selecting checkpoints on gate pools, report all paired final episodes, including failures, per task and seed, with success counts, intervals and gained/lost starts. Keep stage progress secondary to native full success. Rerun the full-system scheduling profile only after a qualified teacher/student configuration exists; teacher changes alone do not establish scheduler gains.

## Outputs and stop conditions

All new artifacts live under `runs/expanded-init-teacher-20261206-v1/`: `pools/{train,gate,report}/`, `qualification/{teacher_id}/`, `recovery/{teacher_id}/`, `collection/`, `students/`, `evaluation/`, and `status.json`. Final reviewed tables and short videos go under `docs/assets/expanded-init-teacher-20261206-v1/`.

Record environment/revision and split checks before running; stop a phase on incompatible actions, invalid resets, sustained reasoning-cap failures or a failed reproduction check. Do not replace those failures with success-only samples in the qualification report. No training run, download, successful allocation or teacher gain is implied by this document.

## Initial dispatch — 2026-12-06

Free ORCD download job `31984726` was observed running. Paired H200 screen job `31984962` is submitted after a successful download, with a two-hour hard cap and automatic cancellation if the dependency fails. This first smoke screen uses **one new reset per task** (Object1/0/2, generation seed 2000), both teachers, identical saved pools, two draws per state and a 280-step horizon. It precedes the five-per-task qualification above; no results are claimed yet.

The exact submitted script and current status are in `runs/expanded-init-teacher-20261206-v1/qualification-pair.sbatch` and `status.json`. The cluster output root has the same relative path under `/orcd/scratch/orcd/012/surajrdy/ssr-opd-control`. Source is isolated in its `code/` folder. Native simulator and collector imports passed on ORCD; 47 targeted local tests passed. Student/main training has **not** started: the RTX 4090 has kernel driver `580.178.04` but userspace libraries `580.196.07`, and reboot approval is pending.

## CUDA recovery — 2026-12-07

An automatic package update installed NVIDIA580.196.07 while kernel580.178.04 remained loaded. The official [NVIDIA580.178.04 archive](https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/NVIDIA-Linux-x86_64-580.178.04.run) passed its integrity check and was **extracted only**, without installation. Matching CUDA/NVML/JIT/compiler and NVIDIA EGL libraries now live privately under `runs/driver-repair-20261207/compat` on the4090. Generic system GLVND and the desktop were left in place.

Launch local project Python through:

```sh
/home/suraj-reddy/ssr-opd-control/runs/driver-repair-20261207/opd-python scripts/simple_vlm_experiment.py evaluate --plan PLAN.json --output NEW_OUTPUT
```

This executable wraps the existing `.venv-smolvla/bin/python` with [with_nvidia_compat.sh](../scripts/with_nvidia_compat.sh). It checks the loaded kernel version, applies matching libraries only to the launched process and its children, and bypasses the old libraries after a reboot changes the kernel driver. It does not repair the globally installed driver stack.

Verified CUDA allocation, matrix multiplication, finite backward gradients and synchronization. A real SmolVLM2-2.2B warm18-NLL student rollout on Object1start31 succeeded at **145 native steps**, matching the archived145-step result, with **79.65ms median inference**,4.56GB peak allocated CUDA memory and zero teacher calls. This is a runtime reproduction check, not a newly trained improvement. See `runs/driver-repair-20261207/cuda-probe.json` and `rollout-summary.json`; the remote rollout folder also contains `trial-31.mp4`. The smoke test exited and released its GPU allocation; two unrelated pre-existing GPU processes remain untouched.

Local CUDA is no longer the study blocker. ORCD authentication expired before the December7 status check, so completion/results of jobs31984726 and31984962 remain unverified. No new main student training has started.
