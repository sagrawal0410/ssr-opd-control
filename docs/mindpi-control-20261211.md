# Does on-policy distillation beat more MindPI demonstrations?

**The student learned. We did not find a consistent benefit from spending labels on on-policy corrections.** On 250 fresh starts, success rose from **22/250 (8.8%)** after two demos per task to **128/250 (51.2%)** with the poster learning loop. At the same label budget, adding demonstration labels alone yielded **121/250 (48.4%)**. The paired OPD difference was **+2.8 percentage points** (95% interval −5.2 to +10.8, two-sided p = 0.564). Changing only the demo replay weights reversed the ranking.

[Watch the 90-second demo](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4) · [Presenter guide](demo/README.md) · [Report PDF](assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) · [Vector figure](assets/mindpi-control-20261211/matched.pdf) · [Paired rollouts and step counts](assets/mindpi-control-20261211/fresh-250.csv) · [All contrasts](assets/mindpi-control-20261211/contrasts.json)

![Success by task and paired differences across 250 fresh layouts](assets/mindpi-control-20261211/matched.png)

## Five tasks on fresh layouts

We ran the [poster’s P2 learning and deployment protocol](full-system-4090.md#13-the-learning-loop-demonstration-heavy-uncertainty-tiered) with a different teacher, **MindPI**, a LIBERO-fine-tuned Qwen3-VL-4B robot policy. Each task used a separate 530,722-parameter action head on a frozen SmolVLM2-2.2B encoder. With MindPI the student predicts sequences of 16 native robot actions. PEAR used macro commands. All new runs used one local RTX 4090 and no cloud compute.

Every column below uses the same 50 starts per task. All students act without teacher calls. The last column gives the teacher’s own performance from reset.

| Task | Two demos | Eight demos | Demos only | Weighted demos | Demos + OPD | MindPI |
|---|---:|---:|---:|---:|---:|---:|
| Cream cheese into basket | 6 | 21 | 23 | 34 | 28 | 50 |
| Alphabet soup into basket | 1 | 20 | 30 | 21 | 28 | 48 |
| Salad dressing into basket | 12 | 38 | 26 | 43 | 35 | 49 |
| Black bowl onto plate | 2 | 21 | 19 | 24 | 26 | 49 |
| Open middle drawer | 1 | 30 | 23 | 26 | 11 | 50 |
| **Successes / 250** | **22** | **130** | **121** | **148** | **128** | **246** |
| **Success rate** | **8.8%** | **52.0%** | **48.4%** | **59.2%** | **51.2%** | **98.4%** |

The poster system gained **116** starts and lost **10** relative to the warm start, a **42.4-point** improvement (95% interval 36.8 to 48.0). Against standard demos only, OPD solved **59** additional starts and lost **52**. The largest gains were salad dressing (+9) and the bowl (+7). The largest loss was the drawer (−12).

**More training starts helped.** At the same 400 updates, fit seed 7 and initial calibration, increasing from two to eight complete demos per task raised success from 22 to 130 (difference +43.2 points, interval 36.8 to 49.6). This check increased the training data from 76 to 314 rows and used no gate. Its budget differs from the matched comparisons.

**Evaluation design.** We locked the policies before running seeds 10000–10049. The 50 new simulator states per task were distinct from one another and from the 84 earlier layouts per task in the training, practice, gate, replication and original evaluation pools. We verified initial observation digests, the frozen policy hashes and zero teacher queries in scored student episodes. The 40 task-policy entries required 37 distinct checkpoints and 1,850 student episodes. Identical checkpoints reuse the same outcomes. After a PC restart, we reran the entire confirmation split. Of 144 interrupted episode records, 91 were readable and reproduced exactly. The remaining 53 were unreadable. Only the complete rerun contributes to the totals.

[Layout checks](assets/mindpi-control-20261211/fresh-layouts.json) · [Checkpoint hashes](assets/mindpi-control-20261211/policies.json) · [Per-task totals](assets/mindpi-control-20261211/counts.json) · [Replay check](assets/mindpi-control-20261211/restart-check.json)

## What comes from the corrections?

The primary comparison uses independently gated final students. The replay controls held the same 242 full-demonstration rows in common and substituted additional demo labels for 57 student-visited rows. The fixed-fit checks remove candidate selection and train from scratch on all 299 rows with seed 7 and 1,600 updates. Matching replay probabilities holds the per-row sampling weight constant, too.

| OPD minus demos | OPD / 250 | Demos / 250 | OPD wins / losses | Difference in points [95% interval] | Paired p |
|---|---:|---:|---:|---:|---:|
| Gated, uniform demos (primary) | 128 | 121 | 59 / 52 | +2.8 [−5.2, +10.8] | 0.564 |
| Gated, matched replay | 128 | 148 | 49 / 69 | −8.0 [−15.2, −0.8] | 0.043 |
| Fixed fit, uniform demos | 131 | 124 | 53 / 46 | +2.8 [−3.6, +9.6] | 0.486 |
| Fixed fit, matched replay | 131 | 144 | 36 / 49 | −5.2 [−11.2, +0.8] | 0.125 |

Only the first comparison was primary. The negative result against gated weighted demos is exploratory and unadjusted for multiple comparisons. With training and replay probabilities held fixed, the estimate still favored demos, but its interval included zero. These results do not establish equivalence or consistent harm.

## What if the only new labels are corrections?

In the [poster’s PEAR run](full-system-4090-results.md), none of five requested full demonstrations succeeded. MindPI completed all 22 in the five-task experiment. The same request rule thus produced different training data. To test the poster’s correction-only situation, we removed all new full demonstrations and repeated the first round with the original student’s own practice states.

Per task we kept the highest Laplace-ranked accepted corrections up to the 75% demonstration floor. The control added the same number of evenly spaced teacher-visited labels from the archive, with identical sampling weights. Both started with 76 rows across tasks and had **24 additional labels**. Each arm trained three fresh candidates per task and used the same +2/20 closed-loop gate. We stopped after one round because the archived second-round corrections were collected by different policies.

| Task | Added labels | Two demos | Extra demo labels | Corrections only |
|---|---:|---:|---:|---:|
| Cream cheese | 5 | 6 | 15 | 14 |
| Soup | 6 | 1 | 1 | 6 |
| Salad dressing | 5 | 12 | 34 | 12 |
| Bowl | 3 | 2 | 22 | 8 |
| Drawer | 5 | 1 | 14 | 1 |
| **Total** | **24** | **22/250** | **86/250** | **41/250** |

The gate promoted three correction heads and four demonstration heads. The remaining tasks kept their starting heads. Compared with the starting policy, the correction arm gained 24 starts and lost five (**+7.6 points**, interval +3.6 to +11.6). The extra-demo arm gained 74 starts and lost ten (**+25.6 points**, interval +19.2 to +32.0). In their direct comparison, corrections won 22 layouts and lost 67 (**−18.0 points**, interval −24.8 to −11.6). This was an exploratory check designed after the primary comparison, reusing those layouts. Neither before/after change isolates the effect of the labels from retraining and candidate selection.

[Per-start outcomes](assets/mindpi-control-20261211/corrections-only.csv) · [Label IDs, gates and paired statistics](assets/mindpi-control-20261211/corrections-only.json)

## Can the teacher recover when the student fails?

MindPI succeeded on **246/250** new starts from reset. We separately tested all **27 failed practice episodes** that supplied 57 accepted corrections. We replayed the student up to the first selected correction in each episode, verified the observation, executed the first archived teacher draw and then let MindPI continue within the original horizon. It rescued **5/27**. None of these assisted continuations entered training or student success totals.

| Practice failures | Cream cheese | Soup | Dressing | Bowl | Drawer | Total |
|---|---:|---:|---:|---:|---:|---:|
| Teacher completed / attempted | 2/8 | 0/6 | 2/4 | 1/2 | 0/7 | **5/27** |

**Timing is a plausible limitation.** In a post hoc split, MindPI rescued 5/10 episodes with at least half the step budget left and 0/17 with less. The reset and recovery experiments use different state distributions. The selected failures may be harder or unrecoverable, and late queries leave fewer steps. These observations cannot show that any individual label was wrong, or that querying earlier would have helped.

[Teacher revision and query count](assets/mindpi-control-20261211/teacher.json) · [Verified continuation records](assets/mindpi-control-20261211/recovery.csv)

## How we matched supervision

For each task, two complete demonstrations initialized the student. In two rounds the student attempted eight practice layouts, then the Laplace uncertainty rule requested full MindPI demonstrations from reset or corrections on states actually visited during failed student episodes. The teacher never took control during scored student rollouts. The [original run](mindpi-poster-20261211.md#where-the-supervision-came-from) records all 22 newly requested full demonstrations and 57 correction requests.

We compared three uses of the same training budget.

- **Demos + OPD** trained on 242 demonstration rows and 57 student-state corrections. Each demonstration row had twice the sampling weight of a correction.
- **Demos only** retained all 242 demonstration rows. We replaced each correction with an unused teacher-visited row on the same task and sampled every row uniformly. We chose the midpoints of equal-sized bins in the remaining archived training sequence ordered by reset seed and turn.
- **Weighted demos** used exactly the same demonstrations as demos only, retaining the lower sampling weight at every replaced position. This preserves the OPD replay probabilities while changing the source of those labels.

Each row contains two MindPI samples of a 16-step native action sequence. All three arms minimized the same two-draw negative log likelihood, a sampled forward-KL objective. OPD here refers to the **source of the correction states**. Only a fraction of the mixed training objective is on-policy.

| Task | Initial rows | Round 1 rows | Round 2 rows | Distinct inputs at R2 | Corrections replaced | Starts with OPD / demos |
|---|---:|---:|---:|---:|---:|---:|
| Cream cheese | 16 | 41 | 64 | 64 | 16 | 10 / 12 |
| Alphabet soup | 18 | 51 | 74 | 73 | 11 | 10 / 12 |
| Salad dressing | 16 | 44 | 55 | 54 | 10 | 8 / 11 |
| Bowl onto plate | 10 | 29 | 34 | 34 | 4 | 8 / 10 |
| Middle drawer | 16 | 48 | 72 | 71 | 16 | 9 / 12 |
| **Total** | **76** | **213** | **299** | **296** | **57** | **45 / 57** |

The comparison matches **labels available for fitting** at each round, including 598 action chunks at the final budget. Three inputs recur in the shared demos. The replacement states span more distinct initial layouts, a potential benefit of spending labels on additional demonstrations. Full trajectories for those replacements were already available. Collecting them from scratch could require more teacher calls. Both controls share the full demonstrations that the OPD policy requested, so this comparison does not test the value of the entire adaptive collection rule.

[Per-task budgets](assets/mindpi-control-20261211/budgets.csv) · [Every replacement and input hash](assets/mindpi-control-20261211/replacements.csv) · [Original teacher requests](assets/mindpi-poster-20261211/teacher-requests.csv)

### Deployment rule

Each round trained three fresh heads per task, 400 updates at seeds 7 and 11 and 1,600 updates at seed 7. The best candidate needed two more successes than the incumbent on 20 selection layouts to replace it. Each arm selected independently. Because some tasks kept a Round 1 head, the final deployed OPD heads used 264 rows including 46 corrections, demos only used 271 rows, and weighted demos used 242. We checked all 90 candidate scores, replay budgets, checkpoint hashes and promotion decisions.

## Original 100 layouts

![Unassisted success counts and paired differences on the earlier layouts](assets/mindpi-control-20261211/previous.png)

[Original two-page summary](assets/mindpi-control-20261211/MindPI-original-100.pdf) · [Vector figure](assets/mindpi-control-20261211/previous.pdf) · [Label plan](assets/mindpi-control-20261211/plan.json) · [Checkpoint hashes](assets/mindpi-control-20261211/policies.json)

We reused seeds 9400–9419 to compare with the original poster replication. The selection starts (9300–9319) were separate. We had seen the OPD scores before designing these controls, so these comparisons are exploratory.

| Training data | Selection, start → R1 → R2 | Evaluation, start → R1 → R2 |
|---|---:|---:|
| Demos + OPD | 12 → 40 → 56 | 15 → 41 → 42 |
| Demos only | 12 → 57 → 66 | 15 → 38 → 46 |
| Weighted demos | 12 → 61 → 67 | 15 → 51 → 53 |

| Task, 20 layouts each | Two demos | Demos only | Weighted demos | Demos + OPD |
|---|---:|---:|---:|---:|
| Cream cheese | 0 | 9 | 17 | 11 |
| Alphabet soup | 0 | 11 | 5 | 9 |
| Salad dressing | 11 | 11 | 14 | 13 |
| Bowl onto plate | 4 | 9 | 9 | 5 |
| Middle drawer | 0 | 6 | 8 | 4 |
| **Total** | **15** | **46** | **53** | **42** |

Relative to demos only, OPD gained 19 starts and lost 23 (−4 percentage points, 95% interval −19 to +11, two-sided p = 0.708). Relative to weighted demos it gained 16 and lost 27 (−11 points, interval −25 to +3, p = 0.199). Neither comparison establishes a positive effect of the corrections. The before/after videos show [a success and a regression](mindpi-poster-20261211.md#two-matched-robot-replays) for the full system.

[Gate scores](assets/mindpi-control-20261211/candidate-gates.csv) · [Original paired starts](assets/mindpi-control-20261211/previous-100.csv) · [Selections and contrasts](assets/mindpi-control-20261211/previous-100.json)

### How sensitive were the results to fitting the action head?

We removed candidate selection and refit the full 299-row pools with the same 400-update recipe and per-row weights. On the 100 gate layouts the OPD and weighted-demo scores were 41 vs. 53 at seed 7, 32 vs. 49 at seed 11 and 19 vs. 24 at seed 23. These [gate scores](assets/mindpi-control-20261211/seed-gate.csv) show substantial fitting variability. They reuse validation layouts and cannot serve as independent test replications. All fits condition on the same two rounds of collected data.

We repeated these same three 400-update fits on the separate original evaluation layouts. Corrections trailed matched demos in all three fits. These runs vary initialization and minibatch sampling while holding the collected data fixed. The 100 layouts recur across seeds, so there are 100 distinct evaluation cases.

| Fit seed | Demos + OPD / 100 | Weighted demos / 100 | Difference |
|---|---:|---:|---:|
| 7 | 40 | 53 | −13 |
| 11 | 30 | 43 | −13 |
| 23 | 26 | 27 | −1 |
| **Mean** | **32** | **41** | **−9** |

[Paired evaluation by fit seed](assets/mindpi-control-20261211/seed-report.csv)

At [1,600 updates with seed 7](assets/mindpi-control-20261211/fixed-gate.csv), the direction changed against weighted demos. On the same gate layouts, the full-budget OPD fit scored 53, weighted demos scored 50 and uniform demos scored 57. The change in ordering across fit recipes makes a consistent advantage for either source hard to establish.

## Separate 500M check

We also checked the [earlier single-round student](mindpi-replication-20261211.md) on its 50 original and 50 replication layouts. Each objective had its own student trajectories. The supervised arm used the first draw for arm MSE and binary gripper supervision. The distributional arm used both draws. Each received a same-budget, same-weight demo comparison. Cream cheese had no failed practice starts and reused the initial head for both comparisons.

| Objective | Rows | Warm start | Demos only | With corrections | Wins / losses vs. demos | Gap, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| DAgger-style MSE | 121 | 55/100 | 58/100 | 57/100 | 13 / 14 | −1 [−11, +9] |
| Two-draw NLL | 124 | 54/100 | 67/100 | 75/100 | 20 / 12 | +8 [−2, +17] |

The 500M NLL advantage over additional demonstrations was promising but inconclusive (p = 0.172). The drawer went from 2 to 16 successes with either source of additional labels. NLL corrections gained seven net bowl successes and five salad dressing successes against demos, but lost four on soup. MSE showed no clear difference (p = 1). In the [eight-demo study](assets/mindpi-multitask-20261208/final_report.json) on the first 50 layouts, adding corrections left NLL at 42/50 and MSE at 29/50. The 500M study used 2,000 updates, a different replay policy and different layouts. Comparing its totals directly with the 2.2B study cannot establish a model-size effect.

[500M MSE](assets/mindpi-control-20261211/mse500.csv) · [500M NLL](assets/mindpi-control-20261211/nll500.csv) · [Per-split comparisons](assets/mindpi-control-20261211/500m.json)

## Inference and claim boundaries

We pair outcomes by task and reset seed. Since five tasks use each numeric seed, we keep the five outcomes together in an exact two-sided sign-flip test and a percentile bootstrap over seeds. We compute the empirical resampling distribution by convolution. Intervals describe layout variation for fixed policies on these tasks. They exclude variation from training on new data or testing on new tasks. Secondary tests are exploratory and unadjusted.

This study used the released [MindPI checkpoint](https://github.com/sagrawal0410/ssr-opd-control/blob/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/nonpear-teacher-study.md) as the requested non-PEAR teacher. We did not fine-tune PEAR or run a controlled PEAR versus MindPI comparison. The tasks span LIBERO Object, Spatial and Goal. The original [scheduler, timing, energy and replay-compression measurements](full-system-4090-results.md) use the PEAR configuration. They remain separate from these student-learning results.

## Reproduction and data files

Run `python3 scripts/reproduce_results.py` from the repository root to recompute the paired tables and chart using the archived outcomes. Run `uv run scripts/run_public_experiment.py` to also fit and score three PEAR action heads on a CPU. The [public experiment](public-experiment.md) measures action prediction on recorded inputs. The closed-loop results here come from the RTX 4090.

The [original learning run](mindpi-poster-20261211.md#reproducing-the-run) and [500M replication](mindpi-replication-20261211.md) supply the teacher archives, student trajectories and initial checkpoints. The 4090 archive of this comparison is under `runs/mindpi-control-20261211`. The original learning run is the sibling directory `mindpi-poster-20261211`. The tables and plots in this directory use no cloud services.

To redraw the original comparison using the paired outcomes in Git, run the following from the repository root with Python and Matplotlib.

```bash
data=docs/assets/mindpi-control-20261211
python scripts/plot_mindpi_control.py "$data" --previous
```

On the 4090, use the student Python wrapper and environment from the original learning run. A new output directory keeps the earlier run intact. The two controls replay archived MindPI labels. The `lock` step freezes the chosen and fixed-fit checkpoints before looking at the separate confirmation layouts.

```bash
out=runs/mindpi-control-reproduction
mkdir -p "$out"
"${student[@]}" scripts/mindpi_control_starts.py "$out/fresh"
for stage in prepare demos weighted; do
    "${student[@]}" scripts/mindpi_control.py "$out" "$stage"
done
for stage in run summarize; do
    "${student[@]}" scripts/mindpi_control_seedcheck.py "$out" "$stage"
done
for loss in mse nll; do
    "${student[@]}" scripts/mindpi_control_500m.py "$out/${loss}500" "$loss"
done
"${student[@]}" scripts/mindpi_control_eval.py "$out" lock
"${student[@]}" scripts/mindpi_control_results.py "$out" runs/mindpi-poster-20261211 "$out/export" --stage previous
```

The controls require the local training archives. Public CSVs contain both successes and failures. The [analysis script](../scripts/mindpi_control_stats.py) uses only the Python standard library.

The confirmation run used a single model process at a time. The following commands use the same shell variables. For the two teacher checks, run the pinned local MindPI service from the original run with its output redirected to a new empty directory. Stop it after the standalone teacher evaluation. In the experiment the server listened on the loopback address only.

```bash
"${student[@]}" scripts/mindpi_control_eval.py "$out" serial
url=http://127.0.0.1:8012
"${student[@]}" scripts/mindpi_control_recovery.py "$out" --url "$url"
"${student[@]}" scripts/mindpi_control_teacher.py "$out" --url "$url"
"${student[@]}" scripts/mindpi_control_seedcheck.py "$out" report
for stage in prepare run; do
    "${student[@]}" scripts/mindpi_control_corrections.py "$out" "$stage"
done
"${student[@]}" scripts/mindpi_control_results.py "$out" runs/mindpi-poster-20261211 "$out/export"
```

To recompute the fresh comparisons and draw the figure from the repository alone, use the following two commands.

```bash
python scripts/mindpi_control_stats.py "$data/fresh-250.csv"
python scripts/plot_mindpi_control.py "$data"
```
