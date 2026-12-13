# PEAR distillation on the RTX 4090

[Experiment plan](full-system-4090.md) · [Poster figures](poster/README.md) · [Recorded demo](demo/README.md) · [Data](assets/full-system-4090/)

We asked a SmolVLM2-2.2B student to pick up a cream cheese box and put it in the basket in LIBERO Object1. Over two rounds it improved from **5/20 to 17/20** on development starts. It finished with just **24 training states**. Getting those labels took considerably more work than fitting the heads.

The December 2 study measured [learning in LIBERO](#learning-in-libero) and [scheduling under replay](#scheduling-and-energy) separately. The [December 3 interactive rehearsal](live-demo-rehearsal-20261203.md) and [five-task MindPI study](mindpi-control-20261211.md) have their own results.

## Learning in LIBERO

The student practiced on starts 2–9. After failed episodes, Laplace uncertainty guided requests for full demonstrations or single-step corrections. We trained candidate action heads on sampled PEAR actions and deployed the best candidate only if it solved at least two more validation starts than the current head. The student acted alone during evaluation.

| P2 · Deployed student | Demo states | Corrections retained | Validation 10–29 | Development 30–49 | Combined |
|---|---:|---:|---:|---:|---:|
| Initial head | 18 | 0 | 5/20 | 5/20 | 10/40 |
| Round 1 | 18 | 3 | 11/20 | 13/20 | 24/40 |
| Round 2 | 18 | 6 | **14/20** | **17/20** | **31/40** |

The combined rate rose from 25% to 77.5%. We used validation to select the head and had used the development starts in earlier work. The combined score describes these 40 starts. An independent [five-task evaluation](mindpi-control-20261211.md) used a different teacher and new layouts.

### What changed between rounds?

- **Teacher demand fell.** The student solved 3/8 practice starts in round one and 4/8 in round two. PEAR's share of macro actions fell from 33.2% to 13.4%. Its calls dropped from 66 to 46.
- **Most teacher work never entered the pool.** All five requested demonstrations failed. They consumed 103 of 112 calls. PEAR supplied nine corrections, of which the final pool retained six to keep at least 75% of its states from demonstrations.
- **Head fitting took seconds.** The [timeline](assets/full-system-4090/live/timeline.jsonl) records about 78 minutes from the first round's start to the second round's end. Fitting took 15 and 11 seconds. Teacher requests, validation, evaluation and waiting for other experiments accounted for most of the time.

[Round log](assets/full-system-4090/live/rounds.jsonl) · [Round 1 evaluation](assets/full-system-4090/live/r1_report_30_49_summary.json) · [Round 2 evaluation](assets/full-system-4090/live/r2_report_30_49_summary.json) · [Learning curve](poster/fig6b-learning-curve.png)

<details>
<summary>Candidate scores, deployment decisions and runtime</summary>

Each candidate used the same training pool within its round. The gate rejected candidates that scored 2/20 in round one and 9/20 in round two. Both winning heads trained for 1,600 updates with seed 7.

| Round | Candidate | Validation | Gained / lost vs. incumbent | Decision |
|---|---|---:|---:|---|
| 1 | `fresh_u400_s7` | 10/20 | +7 / −2 | Passed, runner-up |
| 1 | `fresh_u400_s11` | 2/20 | +1 / −4 | Rejected |
| 1 | `fresh_u1600_s7` | 11/20 | +8 / −2 | Deployed |
| 2 | `fresh_u400_s7` | 9/20 | +3 / −5 | Rejected |
| 2 | `fresh_u1600_s7` | 14/20 | +4 / −1 | Deployed |

[Round 1 gate](assets/full-system-4090/live/r1_gate.json) · [Round 2 gate](assets/full-system-4090/live/r2_gate.json) · [Round 1 pool](assets/full-system-4090/live/r1_pool.json) · [Round 2 pool](assets/full-system-4090/live/r2_pool.json)

The desktop RTX 4090 ran simulation, encoding, control, fitting and validation in separate ordered processes. The P0 check reproduced the [initial head](assets/multi-budget-opd/warm/22b-forward_kl.pt) at 5/20 on validation with 77.1–77.5 ms median inference. The student used PyTorch 2.13.0+cu130 and Transformers 5.22.2.

A separate Modal B200 served `mit-han-lab/Qwen3.8-27B-PEAR-NVFP4` asynchronously at revision `550e58fc944fce57739253a9a880b7615177acc5`. The server used vLLM 0.28.0, Transformers 5.10.4, `max_num_seqs=8` and model name `pear-27b-nvfp4-550e58fc-low`. Median latency was 13.0–15.6 seconds per two-draw turn.

</details>

## Scheduling and energy

The P1 stress test replayed archived observations and PEAR delays on a desktop RTX 4090. It released one decision every 800 ms with a 100 ms deadline. Each arrival triggered two candidates with 400 updates and 280 gate decisions each.

| Mode | Decisions over 100 ms | p99 | Updates/hour | Average power |
|---|---:|---:|---:|---:|
| Inference alone | 7/375 (1.9%) | 103.7 ms | 0 | 62.3 W |
| **Scheduled GPU** | **38/750 (5.1%)** | **106.9 ms** | **43,252** | **202.8 W** |
| Unscheduled GPU | 340/750 (45.3%) | 152.1 ms | 48,057 | 217.7 W |
| Unscheduled CPU | 219/375 (58.4%) | 164.9 ms | 48,096 | 165.9 W |

`ResourceGate` reduced the miss rate **8.9×** relative to unscheduled GPU training, kept 90% of its update rate and completed eight of ten rounds. The p99 response time was 3.2 ms above inference alone. Even inference alone missed some deadlines.

The median head swap took 6.6 ms. Training added 147.2 MB of allocated GPU memory. Energy per decision fell from 173.9 J to 162.0 J relative to unscheduled GPU training.

[Full timing and power table](assets/full-system-4090/stress/stress.md) · [Raw measurements](assets/full-system-4090/stress/stress_summary.json) · [Stress test figure](poster/fig6a-stress-test.png)

## Corrections versus demonstrations

The P3 comparison held the pool size at 32 states. We trained fresh heads using the same 2:1 replay recipe and compared their validation scores against the earlier three-seed demonstration reference.

| Training pool | Initialization | Seeds | Successes per seed out of 20 | Mean |
|---|---|---|---|---:|
| Demonstrations + corrections | Fresh | 7, 11, 23 | 5, 0, 3 | 2.67 |
| Demonstrations + corrections | Initial head | 7, 11 | 6, 5 | 5.50 |
| Demonstrations, recipe check | Fresh | 7 | 8 | 8.00 |
| Demonstrations, reference | Fresh | 7, 11, 23 | 11, 15, 9 | 11.67 |

The fresh correction heads fell well short of the 10.67/20 target, set one success below the demonstration reference. We kept demonstrations as the majority of the replay pool. The live learning curve measures the full system, including retraining and candidate selection. It cannot isolate the benefit of corrections.

[Evaluation group 1](assets/full-system-4090/fair/eval_g1_summary.json) · [Evaluation group 2](assets/full-system-4090/fair/eval_g2_summary.json) · [Comparison figure](poster/fig-p3-fair-corrections.png)

## Model size and replay storage

The earlier P4a profile measured a different workload from the full replay stress test. On the same [32-state demonstration study](assets/multi-budget-opd/README.md), the larger encoder solved 11 more development starts.

| Student | Peak GPU memory | Inference p99 | p99 with shadow updates | Successes on 30–49 |
|---|---:|---:|---:|---:|
| SmolVLM2-500M | 1.10 GB | 51.7 ms | 70.1 ms | 5/20 |
| SmolVLM2-2.2B | 4.56 GB | 76.7 ms | 91.7 ms | 16/20 |

P4b changed the precision of stored replay features while keeping gripper and history columns exact. With seed 7, FP16 matched the earlier FP32 reference of 11/20. The fresh FP32 rerun scored 8/20. The INT8 head failed every validation start.

| Format | Bytes/state | MiB per 1,000 states | Size reduction | Validation |
|---|---:|---:|---:|---:|
| FP32 rerun | 28,792 | 27.46 | 1.00× | 8/20 |
| [FP16](assets/full-system-4090/extras/demo32_fp16.pt.json) | 16,056 | 15.31 | 1.79× | [11/20](assets/full-system-4090/extras/eval_fp16_summary.json) |
| [INT8](assets/full-system-4090/extras/demo32_int8.pt.json) | 9,692 | 9.24 | 2.97× | [0/20](assets/full-system-4090/extras/eval_int8_summary.json) |

[Device profile](assets/simple-handoff/concurrent-scheduler-profile.json) · [Footprint figure](poster/fig6d-tinyml-extras.png)
