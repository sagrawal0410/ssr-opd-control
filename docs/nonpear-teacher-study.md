# Non-PEAR teacher screen

Shaurya's requested order is: qualify a different teacher, expand task coverage,
then increase the number of random starts if needed. This supersedes the
PEAR-LIBERO-only-first ordering in `expanded-init-teacher-study.md`.

The current candidate is **Qwen/Qwen3-VL-32B-Instruct**, revision
`0cfaf48183f594c314753d30a4c4974bc75f3ccb`, on an MIT ORCD H100 (80 GB).
It is a base Qwen vision-language model, not PEAR and not a pretrained robot
policy. Its ability to control LIBERO must be measured. The smaller 8B candidate
is pinned at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` for a local fallback.
No Modal or other paid cloud compute is used.

## First check

Run Object1 (cream cheese), Object0 (soup), and Object2 (salad dressing) from the
same seed-2000 layouts as the archived PEAR screen. Use the same two camera views,
measured robot proprioception, centimeter/radian macro commands, and 280-step
horizon. No ground-truth object poses enter the teacher prompt. Request two
independent samples at temperature 0.3 and always execute sample zero; preserve
both outputs, invalid responses, timeouts, native outcomes, latency, and videos.
This is a small usefulness screen, not evidence of statistically significant
teacher superiority or student learning.

The Qwen profile uses its own pinned processor/tokenizer, an 8,192-token context,
512 output tokens, one visual transition and a 12-transition measured-action
ledger. It sends no PEAR reasoning-effort, thinking-budget, or hidden-reasoning
history arguments. Completion validation accepts legitimate non-thinking Qwen
responses while retaining strict model identity, sample indexing, action parsing,
and truncation checks. PEAR's existing reasoning-cap guard remains unchanged.

The 8B processor was tested on real LIBERO reset and transition observations:
1,267 and 2,327 prompt tokens respectively. This establishes interface compatibility,
not robot competence. The 32B checkpoint independently passed the same native
processor preflight with the same token counts on ORCD; the receipt is
`docs/assets/nonpear-teacher/qwen32b-processor-preflight.json`. Live server identity
and actual robot competence remain separate checks.

## Next steps, conditional on measured competence

1. Inspect failure videos and actions. If useful, expand to additional Object tasks
   and different manipulation types in LIBERO Goal/Spatial. Keep teacher screening,
   student training, tuning, and final evaluation layouts separate.
2. Verify recovery from actual failing student prefixes. Successful teacher-reset
   demonstrations alone do not establish useful on-policy correction labels.
3. Train matched base-VLM students with replay-only controls, teacher demonstrations,
   DAgger first-draw MSE, and two-sample forward-KL/NLL on student-visited states.
   Compare identical data/update budgets with fresh optimizers and unassisted
   native evaluation. Do not call one model's shared trajectories another model's
   own-policy data.
4. Increase random-start/data volume only after the teacher and learning mechanics
   pass those checks. Preserve regressions and failed teacher episodes.

If prompted Qwen control is weak, a pretrained robotics teacher is the next
candidate, rather than immediately scaling unreliable labels. GR00T-N1.7-LIBERO
is Qwen-derived but currently blocked by the required Cosmos checkpoint's access
grant. OpenVLA-OFT is a nongated alternative. These native-action teachers need
their own camera/proprioception/action adapter; they cannot be substituted for
centimeter macros. A deterministic teacher also cannot supply two genuinely
stochastic action samples simply by duplicating predictions.

## Recovered earlier run

ORCD download job `31984726` completed. Screen job `31984962` failed because the
PEAR-LIBERO-only tokenizer revision was not supported by the old PEAR token gate;
the model served successfully but **zero candidate episodes ran**. The PEAR
generalist control produced no success in three 900-second episodes, all stopped
before the native horizon. These are time-censored results, not three completed
280-step failures. Receipts: `runs/nonpear-teacher-20261207/orcd-recovery/`.

## Matched student baseline, December 8

Two preserved 2.2B NLL heads were evaluated on the same seed-2000 scenes on the
RTX 4090, with no teacher calls or new training. Both heads were trained only
on Object1. Median inference latency was 77–78 ms; peak allocated VRAM was 4.56 GB.

| Task | warm18 | demos32 | Interpretation |
|---|---|---|---|
| Object1: cream cheese | Fail, 280 steps | Success, 113 steps | New layout of the trained task |
| Object0: soup | Fail, 280 steps | Fail, 280 steps | Untrained-task transfer |
| Object2: salad dressing | Fail, 280 steps | Fail, 280 steps | Untrained-task transfer |

On Object1 the warmstart never lifted the target; demos32 lifted it 22.1 cm
and completed placement. These are **one-layout diagnostics**, not a benchmark
or new on-policy improvement. They reproduce the value of existing PEAR
demonstrations while exposing the lack of task breadth.

[Full receipts](assets/nonpear-teacher/student-baselines.json),
[warm18 failure video](assets/nonpear-teacher/object1-seed2000-warm18-failure.mp4),
[demos32 success video](assets/nonpear-teacher/object1-seed2000-demos32-success.mp4).
The warm18 pre-close boundary is archived for a teacher-recovery diagnostic;
the seed-2000 screen is not an untouched final evaluation split.

## Entry points

- `scripts/qwen_local_lease.py`: pinned, offline, bounded serving on an assigned GPU.
- `scripts/qualify_pear_teacher.py`: shared reset-screen runner; select
  `completion_profile="qwen3_vl_instruct"` in its template.
- `scripts/collect_pear_trajectories.py`: shared native trajectory collector.
- `src/ssr_opd/vlm_prompt_budget.py`: Qwen-specific CPU prompt validation.
- Local run receipts: `runs/nonpear-teacher-20261207/`.
- ORCD run: `/orcd/scratch/orcd/012/surajrdy/ssr-opd-control/runs/nonpear-teacher-20261207-qwen32b/`.

The 4090 remains usable through `scripts/with_nvidia_compat.sh`; its known student
rollout was reproduced after the driver workaround. Keep that serving/runtime
repair separate from claims about new distillation gains.
