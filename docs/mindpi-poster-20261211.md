# MindPI with Laplace handoff and closed-loop deployment

[The matched-budget follow-up](mindpi-control-20261211.md) tests how much of this improvement can be attributed to on-policy corrections. On these same 100 starts, demos alone reached 46 successes. On 250 new starts, the poster student scored 128 and demos alone scored 121.

**The student solved 15 of 100 fresh starts before refinement, 41 after Round 1 and 42 after Round 2.** Most of the gain came in the first round. Both rounds used the poster's demonstration and correction policy, with a native-action student adapted to MindPI. All results below come from the local RTX 4090 on December 11, 2026.

![Student success by round and task](assets/mindpi-poster-20261211/learning.png)

[Vector figure](assets/mindpi-poster-20261211/learning.pdf) · [Verified results](assets/mindpi-poster-20261211/results.json) · [Paired outcomes](assets/mindpi-poster-20261211/paired-report.csv)

## Fresh layouts, student acting alone

Each task used 20 paired, fresh initializations. The gate had no access to this set. MindPI was shut down before the first report episode.

| LIBERO task | Two demos | Round 1 | Round 2 | New successes / lost vs. start |
|---|---:|---:|---:|---:|
| Cream cheese into basket | 0 | 7 | 11 | +11 / −0 |
| Alphabet soup into basket | 0 | 7 | 9 | +9 / −0 |
| Salad dressing into basket | 11 | 13 | 13 | +5 / −3 |
| Black bowl onto plate | 4 | 10 | 5 | +5 / −4 |
| Open middle drawer | 0 | 4 | 4 | +4 / −0 |
| **All five tasks** | **15/100** | **41/100** | **42/100** | **+34 / −7** |

The prespecified final comparison gained **27 percentage points**. An exact two-sided McNemar test on 34 gains and seven losses gives *p* = 0.0000253. This compares paired layouts for these fixed policies. It treats task-layout pairs as independent and does not measure variability across independent training runs or new tasks.

**Round 2 added only one net success** over Round 1, with 14 gains and 13 losses (*p* = 1.0). Cream cheese and soup gained six successes together, but the bowl lost five. The new bowl head improved on the gate from 8 to 11, then dropped from 10 to 5 on fresh layouts. Seven previously successful bowl layouts failed and two new ones succeeded. A gain on the gate did not guarantee a gain elsewhere.

### Two matched robot replays

- [Cream cheese, start 9400](assets/mindpi-poster-20261211/cream-cheese.mp4) shows a timeout at 280 steps before refinement and success at step 120 after deployment.
- [Salad dressing, start 9402](assets/mindpi-poster-20261211/salad-dressing.mp4) shows the opposite. The initial student succeeded at step 105 and the deployed student timed out.

These are the first gain and first loss in the fixed task and start order. We replayed the actual control sequences with full rendering and verified [every decision input and both outcomes](assets/mindpi-poster-20261211/replays.json). The paired videos show the front camera at 20 Hz and hold the last frame after an early success. Replays do not enter the totals.

## What the gate selected

The same 20 selection starts per task were reused between rounds. These scores guided deployment and are separate from the fresh evaluation above. Each cell of three scores follows the same order, 400 updates at seed 7, 400 at seed 11 and 1,600 at seed 7.

| Task | Start | Round 1 candidates | Selected | Round 2 candidates | Final selection |
|---|---:|---|---:|---|---:|
| Cream cheese | 1 | 1 / 3 / **4** | 4 | **13** / 4 / 13 | 13 |
| Alphabet soup | 1 | 5 / 6 / **7** | 7 | 9 / **11** / 11 | 11 |
| Salad dressing | 8 | 11 / 3 / **14** | 14 | 5 / 10 / 15 | 14 retained |
| Bowl on plate | 2 | 7 / 2 / **8** | 8 | 9 / 4 / **11** | 11 |
| Middle drawer | 0 | 2 / **7** / 0 | 7 | 5 / 3 / 3 | 7 retained |
| **Total out of 100** | **12** | | **40** | | **56** |

The gate promoted all five tasks in Round 1 and three in Round 2. The best new drawer head lost two successes, and salad dressing gained just one. Both kept their Round 1 heads. These decisions illustrate the two-success threshold. The rejected heads were never run on the fresh report split, so their performance there is unknown.

## Where the supervision came from

MindPI completed all 22 requested demonstrations across two rounds. Its 223 new queries produced 166 demonstration rows and 57 on-policy correction rows. Both action samples from every new training row matched the teacher log. No teacher query was made during a student rollout. The 76 starting rows came from ten archived demonstrations.

| Task | Starting rows | New demos | Total demo rows | Correction rows | Distinct inputs |
|---|---:|---:|---:|---:|---:|
| Cream cheese | 16 | 4 | 48 | 16 | 64 |
| Alphabet soup | 18 | 5 | 63 | 11 | 73 |
| Salad dressing | 16 | 4 | 45 | 10 | 54 |
| Bowl on plate | 10 | 4 | 30 | 4 | 34 |
| Middle drawer | 16 | 5 | 56 | 16 | 71 |
| **Total** | **76** | **22** | **242** | **57** | **296** |

Three inputs recurred in the second round. The table describes all 299 collected training rows. The five deployed heads used 264 rows in total, including 46 corrections, because two tasks retained earlier heads.

[Per-start report](assets/mindpi-poster-20261211/paired-report.csv) · [All 700 gate episodes](assets/mindpi-poster-20261211/gate.csv) · [Laplace scores and thresholds](assets/mindpi-poster-20261211/laplace.json) · [Teacher requests](assets/mindpi-poster-20261211/teacher-requests.csv) · [Fixed design](assets/mindpi-poster-20261211/design.json)

## What ran on the RTX 4090

The experiment reproduces the **P2 learning and deployment protocol** in [the poster plan](full-system-4090.md#13-the-learning-loop-demonstration-heavy-uncertainty-tiered). It uses the existing LIBERO-fine-tuned MindPI teacher, based on Qwen3-VL-4B. MindPI and the frozen SmolVLM2-2.2B student shared one desktop GPU in ordered phases. No cloud compute was used.

- **Starting policy.** For each task we re-encoded two previously successful MindPI demonstrations from seeds 5000 and 5001. Each task has its own 530,722-parameter action head and fixed calibration from its two demonstrations. Only the head learns. The warm start used 400 updates with seed 7.
- **Laplace handoff.** The deployed student ran unassisted on eight practice layouts per task in each round. We estimated uncertainty from the last hidden layer and the inverse regularized precision matrix of the deployed head's training features. We weighted each example by predicted XYZ precision averaged over the action chunk and mixture components. A failed episode with a score above the practice 95th percentile could trigger a fresh demonstration from reset. We allowed three attempts per task in Round 1 and two in Round 2 and retained successful demonstrations only. The remaining failed episodes could supply up to three student-visited states above the remaining 88th percentile, spaced at least two decisions apart. The teacher never took over a student's episode.
- **Distributional training.** MindPI supplied two independent 16-step action chunks per query. The first draw controlled teacher demonstrations. Both draws trained the student by negative log likelihood, the sampled forward-KL objective. Demonstrations occupied at least 75% of each cumulative replay pool and received twice the per-row sampling weight of corrections. Repeated visits count as replay rows. The [results file](assets/mindpi-poster-20261211/results.json) also reports distinct model inputs.
- **Candidate selection.** Each round with new labels trained three fresh heads on the same pool, using 400 updates with seeds 7 and 11 and 1,600 updates with seed 7. The optimizer was AdamW with a batch of 16, weight decay 0.01, cosine learning rate from 0.0003 to 0.00001, hidden dropout 0.1 and input jitter 0.02 excluding the prior gripper command. The best candidate needed two additional successes on the same 20 gate starts to replace the incumbent. Ties between candidates used the listed order.
- **Evaluation.** Practice used seeds 9100–9107 in both rounds. Selection used 9300–9319. We fixed all decisions before evaluating 9400–9419. Each task had 48 new layouts, distinct from its prior 36 sampled layouts. We checked initial camera, instruction and proprioception digests for pairing. An unchanged checkpoint reuses its evaluation. Horizons were 280 steps for the three Object tasks, 220 for Spatial and 300 for Goal. Every score comes from native LIBERO success.

### How to interpret this comparison

The original PEAR student predicted a macro command from two observations and action history. MindPI predicts a sequence of native controls, so this student uses a two-component Gaussian arm and Bernoulli gripper model over 16 steps. Its 3,595 inputs include current camera and instruction features, RGB thumbnails and robot state. The student uses the actual previous gripper command. The [older 500M study](mindpi-replication-20261211.md) also used native controls, with different training, layouts and model size.

The comparison measures the combined effect of fresh demonstrations, student-state corrections, retraining and gated selection. It cannot isolate the contribution of single-step OPD, rank MindPI against PEAR, or establish the effect of model size. The five tasks each have one training run and one head per deployment. The 20 starts per task measure layout variation. These runs do not measure the concurrent scheduler, deadline misses or energy.

## Reproducing the run

The 4090 archive is under `runs/mindpi-poster-20261211/`. It contains per-task heads, cumulative pools, requests, labels, practice observations, gate decisions and unassisted report trajectories. Exact model revisions and checkpoint hashes are in [results.json](assets/mindpi-poster-20261211/results.json). Use a new output directory for a rerun.

The following commands use the machine's existing VLAFlow checkout, prepared MindPI weights, frozen 2.2B snapshot, LIBERO simulator and archived demonstration pools. Run from the project root on the 4090 with these scripts on disk. Start the local teacher in a separate terminal with the same environment. Stop that server after both rounds have collected their labels.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
old=runs/mindpi-multitask-20261208
out=runs/mindpi-poster-reproduction
driver=runs/driver-repair-20261207
student=(bash "$driver/with_nvidia_compat.sh" "$PWD/$driver/compat" .venv-student-cuda/bin/python -u)
mkdir -p "$out/server"

# Teacher terminal
"${student[@]}" scripts/qualify_mindpi_teacher.py serve \
  --source-root "$PWD/external/VLAFlow" \
  --checkpoint "$PWD/$old/mindpi-prepared/checkpoints/steps_100000_pytorch_model.pt" \
  --output "$out/server/teacher" --unnorm-key franka --host 127.0.0.1 --port 8012 --wall-seconds 7200

# Student terminal, after the teacher reports ready
"${student[@]}" scripts/mindpi_poster_pools.py "$out" "$old" runs/mindpi-review-20261211
"${student[@]}" scripts/mindpi_poster_prepare.py "$out" "$old"
"${student[@]}" scripts/mindpi_poster_rollouts.py "$out"
"${student[@]}" scripts/run_mindpi_poster.py "$out" rounds
"${student[@]}" scripts/run_mindpi_poster.py "$out" report
"${student[@]}" scripts/mindpi_poster_replay.py "$out"
"${student[@]}" scripts/mindpi_poster_results.py "$out" "$out/export"
"${student[@]}" scripts/plot_mindpi_poster.py "$out/export"
```
