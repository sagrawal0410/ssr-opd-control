# Does on-policy distillation beat more MindPI demonstrations?

**On the original five-task evaluation, the poster system learned, but the comparison does not show an advantage for on-policy corrections.** The two-demo student solved 15 of 100 layouts. After two rounds it solved 42 with corrections, 46 with demonstration labels alone and 53 with demonstration labels using the same replay weights as the correction pool.

[Two-page results brief](assets/mindpi-control-20261211/MindPI-original-100.pdf) · [Comparison figure](assets/mindpi-control-20261211/previous.pdf)

We ran the [poster's learning and deployment protocol](mindpi-poster-20261211.md) with **MindPI**, a LIBERO-fine-tuned Qwen3-VL-4B robot policy. The student uses a frozen SmolVLM2-2.2B encoder and a separate 530,722-parameter action head per task. All scores measure native LIBERO success with the student acting alone, unless explicitly labeled as teacher results. All new runs used one local RTX 4090 and no cloud compute.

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

[Vector figure](assets/mindpi-control-20261211/previous.pdf) · [Label plan](assets/mindpi-control-20261211/plan.json) · [Checkpoint hashes](assets/mindpi-control-20261211/policies.json)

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

This study used the released [MindPI checkpoint](nonpear-teacher-study.md) as the requested non-PEAR teacher. We did not fine-tune PEAR or run a controlled PEAR versus MindPI comparison. The tasks span LIBERO Object, Spatial and Goal. The original [scheduler, timing, energy and replay-compression measurements](full-system-4090-results.md) use the PEAR configuration. They remain separate from these student-learning results.

## Reproduction and data files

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
