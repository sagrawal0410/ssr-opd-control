# Does the MindPI student improve on new LIBERO starts?

**One round of distributional OPD improved success from 26/50 to 35/50 on 50 new layouts.** The student solved 15 starts that previously failed and lost six that previously succeeded. The original improvement was 28/50 to 40/50. The new result has the same direction, with a smaller gain and substantial variation by task.

We froze the checkpoints from the [original study](mindpi-multitask-opd-20261208.md) before generating the new layouts. MindPI is a LIBERO-fine-tuned VLA based on Qwen3-VL-4B. Each task uses a separate action head on a frozen SmolVLM2-500M encoder. All evaluation episodes ran in LIBERO on the local RTX 4090 without teacher assistance.

![Paired student success on the original and new starts](assets/mindpi-replication-20261211/paired-success.png)

[Vector figure](assets/mindpi-replication-20261211/paired-success.pdf) · [Every paired result and step count](assets/mindpi-replication-20261211/paired-results.csv) · [Summary and checkpoint hashes](assets/mindpi-replication-20261211/summary.json)

## What changed on the new starts?

| Task | Distributional NLL, before → after | DAgger-style MSE, before → after | NLL with extra demonstration labels |
|---|---:|---:|---:|
| Cream cheese | 10/10 → 10/10 | 9/10 → 9/10 | 10/10 |
| Alphabet soup | 6/10 → 1/10 | 5/10 → 6/10 | 3/10 |
| Salad dressing | 6/10 → 10/10 | 9/10 → 7/10 | 7/10 |
| Bowl on plate | 4/10 → 6/10 | 6/10 → 6/10 | 3/10 |
| Middle drawer | 0/10 → 8/10 | 0/10 → 0/10 | 8/10 |
| **All five tasks** | 26/50 → 35/50 | 29/50 → 28/50 | 31/50 |

The strongest change came from opening the middle drawer. On the combined 100 starts, that task alone accounts for 14 of the 21 additional NLL successes. The soup task regressed on both sets. The cream-cheese students solved every practice start, so they received no corrections. We reused each unchanged policy's exact result in all applicable columns.

Two selected examples show how the effect differs even within the object suite. Both clips use the same layout on each side and show the front and wrist cameras. We replayed the checkpoints with recording enabled and verified the original success flag, native step count and decision count. The shorter trajectory holds its final frame. Replays do not add trials to the table.

- [Salad dressing, start 8102](assets/mindpi-replication-20261211/salad-dressing-8102.mp4) — timeout at step 280 before OPD, success at step 121 afterward.
- [Alphabet soup, start 8101](assets/mindpi-replication-20261211/soup-8101.mp4) — success at step 137 before OPD, timeout at step 280 afterward.

## Does the source of the additional labels matter?

**At 124 labeled states, OPD scored 35/50 and extra demonstration labels scored 31/50.** OPD won ten paired starts and lost six (two-sided exact McNemar p = 0.454). Both reached 8/10 on the drawer, up from 0/10. These data leave open how much of the overall gain came specifically from choosing student-visited states.

We held the initial 76 training states fixed across five tasks. The distributional student added 48 labels from its own failed practice episodes. For the comparison, we replaced those labels with 48 teacher-visited states sampled from the other six archived demonstrations per task. Each task received the same number of extra labels as in its OPD round. Within each task we ordered the additional states by training seed and query, divided them into equally sized bins and selected each bin's midpoint. No evaluation outcomes were used to choose examples.

Both fits used two MindPI action chunks per state, the same feature calibration from two demos, seed 7, 2,000 AdamW updates and a 75% to 25% split of the training weight between original and additional states where corrections were available. This exploratory comparison matches the number of **states used for fitting**. The extra demonstration pool was already collected in full, so collection costs differ. The MSE comparison uses the first draw for arm regression and binary gripper supervision. It selected 45 states on its own trajectories, for 121 labeled states total. Differences between MSE and NLL reflect all of these choices.

## How strong is the evidence?

The primary comparison on the new 50 layouts was NLL before and after OPD (26/50 → 35/50, exact two-sided McNemar p = 0.078). The original comparison was 28/50 → 40/50 (p = 0.017). Pooled across both sets, NLL rose from **54/100 to 75/100** and MSE rose from **55/100 to 57/100**. The pooled results include the original study and are descriptive. All p-values are unadjusted. We tested new starts for five fixed tasks using one training seed. We cannot infer robustness to retraining or performance on new tasks.

We used LIBERO's native task check, with 280 simulator steps for object tasks, 220 for the bowl and 300 for the drawer. The original run used training seeds 5000–5007, practice seeds 7000–7007 and evaluation seeds 6000–6009. We generated seeds 8100–8109 for each task using the same simulator and checked that each task's 36 serialized layouts were distinct. The archived salad-dressing run on seed 6000 reproduced at step 121 before fresh evaluation. There were 180 new before/after rollouts plus 40 new demonstration-control rollouts. No training or teacher queries used either evaluation set.

The [archive audit](assets/mindpi-replication-20261211/original-episodes.json) covers 40 teacher demonstrations, 160 practice episodes and 530 student evaluation episodes. MindPI succeeded on all 40 demonstration starts. We did not compare it with PEAR on those same starts. On the original eight-demo benchmark, corrections left aggregate NLL at 42/50 and MSE at 29/50. The new evaluation focuses on the two-demo setting.
