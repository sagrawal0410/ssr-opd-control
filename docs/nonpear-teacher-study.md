# Non-PEAR teacher screen

Shaurya's requested order is: qualify a different teacher, expand task coverage,
then increase the number of random starts if needed. This supersedes the
PEAR-LIBERO-only-first ordering in `expanded-init-teacher-study.md`.

The first screened candidate was **Qwen/Qwen3-VL-32B-Instruct**, revision
`0cfaf48183f594c314753d30a4c4974bc75f3ccb`, on an MIT ORCD H100 (80 GB).
It is a base Qwen vision-language model, not PEAR and not a pretrained robot
policy. Its ability to control LIBERO must be measured. The smaller 8B candidate
is pinned at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` for a local fallback.
No Modal or other paid cloud compute is used. The current teacher is the
Qwen-derived MindPI LIBERO policy; its initial three-episode pilot passed below.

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

The current candidate is the released Qwen-derived **MindPI LIBERO flow policy**,
`EmberNoWeither/MindPI_OXEMix_LIBERO_Finetuned` at
`e139df5c149e353cc0a16b9cb6ea3f35d74a156f`, with VLAFlow source
`0343ee3dcb360bef45bd6650480548bb029eface`. Both its weights and the required
Qwen3-VL-4B backbone are downloaded; an isolated runtime imports successfully.
Its initial reset pilot succeeded on three tasks. It samples fresh flow noise for each
16-step action chunk, so two calls can supply genuine distributional targets.
These are native controller actions: use a separate action head and normalization,
never the old centimeter-macro head or mixed PEAR macro replay.

MindPI's first GPU attempt loaded all checkpoint weights strictly, with a BF16
backbone and FP32 flow expert, but its first inference failed because Triton's
compiler could not find `Python.h`. No native actions ran. A corrected bounded
ORCD retry (`32185455`) supplies the same Python-header setting used by the
working Qwen server. After reconnecting, the retry was verified as completed with
exit code zero: Object1 succeeded at 125 native steps, Object0 at 131, and Object2
at 115. It accepted 25 queried states / 50 genuine action-chunk samples, always
executing draw zero. **Do not interpret the initial attempt as 0/3 task success**.
[Pilot receipt](assets/nonpear-teacher/mindpi-qualification.json).

This is one layout per task, and all three tasks place an object into a basket.
It establishes a working teacher pilot, not broad task coverage, superiority to
PEAR, recovery ability, student learning, or an OPD gain. MindPI already received
robotics pretraining and LIBERO fine-tuning; we have not fine-tuned PEAR here.

The new native student path is isolated in `src/ssr_opd/native_chunk.py` and
`scripts/native_vlm_features.py`. It supports coherent first-draw arm MSE plus
gripper BCE, or two-draw NLL over a whole-chunk Gaussian/Bernoulli mixture.
All branches retain exact encoder/runtime identity and fixed TRAIN calibration.
The 507,482,304-parameter base VLM successfully encoded real reset observations
from Object1/0/2 on the RTX 4090: three 2,507-dimensional feature vectors,
1.10 GB peak CUDA allocation. That initial check alone did not demonstrate
learning. [Receipt](assets/nonpear-teacher/native-student-feature-smoke.json).

**The subsequent short native learning test now works:** MSE and distributional
NLL both reproduced one explicitly designated TRAIN demonstration at step 125,
with no teacher calls. On fresh layouts 5010/5011 excluded from those fits, MSE
improved from 0/2 to 1/2 and NLL from 0/2 to 2/2. A separate clean two-demo
TRAIN collection on seeds 5000/5001 also succeeded; its matched 2,000-update
students each reproduced both training starts and repeated the same gate
results: MSE 0/2 → 1/2, NLL 0/2 → 2/2, with zero teacher calls. The gate was
reused for this replication and is not confirmatory. This is small-sample
demonstration distillation, **not an own-policy correction gain**.
See [the report, before/after videos, and checkpoints](mindpi-short-test.md).

## Reassessment before native student training, December 8

Prompted generic Qwen was an unreliable route to low-level control in our checks.
MindPI is already an actual Qwen-derived VLA, with a flow action expert rather
than text-prompted movement commands. The official
[Qwen-VLA repository](https://github.com/QwenLM/Qwen-VLA) describes Base and
Instruct policies, but the checked public tree contains README/assets and we did
not find runnable public weights or inference code there. The released
[StarVLA QwenPI checkpoint](https://huggingface.co/StarVLA/Qwen3-VL-PI-LIBERO-4in1)
is a possible second teacher, not a model we have run or verified locally.

Teacher competence does not validate the student design. A frozen 500M encoder
and randomly initialized chunk head trained on a few dozen observations may
memorize examples without learning precise visual control. The native 16-step
action space also differs from the previous PEAR macro-policy experiments.
Neither a larger head nor another teacher alone establishes a fix.

The next checks, before substantial collection or training, are:

1. Replay archived teacher chunks from their exact resets and confirm execution
   parity; confirm cached and live student features/actions agree.
2. Fit a short MSE baseline on a separate TRAIN trajectory, then execute it from
   that same start and inspect its first divergence. Low training loss alone is
   insufficient. Treat the frozen-head design as a diagnostic baseline.
3. If it cannot reproduce TRAIN behavior, isolate representation, decoder, and
   action-error accumulation. Compare trainable VLM adapters or an established
   action decoder as controlled changes; do not assume more labels solve it.
4. Check distinct manipulation types and actual student-prefix teacher recovery
   before scaling the number of random starts.
5. Once the student learns, compare matched-budget extra teacher demonstrations
   against genuine student-visited corrections, with MSE and two-draw NLL and
   untouched unassisted evaluation starts. Do not promise that NLL must win.

Students retain base-VLM initialization, as requested. A robotics-pretrained
student would be an explicitly separate baseline. The review initially paused
launches; the user subsequently authorized the bounded short checks reported
above. No long training run has been started.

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

## Qwen-32B qualification outcome, December 8

Qwen served correctly on an ORCD H100, but it **did not qualify as a useful
robotics teacher** in these bounded diagnostics. Initial responses omitted
required action fields and were rejected before execution. An explicit full
action schema fixed formatting; it did not fix grounded control.

| Test after schema fix | Outcome | Bound reached |
|---|---|---|
| Object1 reset | No success, 145 native steps / 21 action pairs | Episode wall time |
| Object0 reset | No success, 183 native steps / 14 action pairs | Remaining wall time |
| Object2 reset | Not run; zero queries | Global wall time exhausted |
| Object1 failed student prefix, action-only | No success, 88 native steps / 30 teacher pairs | Macro limit |
| Same prefix, explicit visual action planning | Failure, 280 native steps / 15 teacher pairs | Full native horizon |

The two reset cases are **time-censored**, not completed 280-step failures.
The action-only recovery stagnated; the visual-planning trace confused objects
and direction signs and never achieved native task success. Valid JSON and
uncapped responses therefore do not establish useful correction labels.
All failures are retained, **zero student updates used these labels**, and the
bounded Qwen server closed with its assigned GPU at 0 MiB and no processes.
[Machine-readable results](assets/nonpear-teacher/qwen32b-qualification.json).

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
