# MindPI distillation with a 500M student

The [two-round poster experiment](mindpi-poster-20261211.md) adds Laplace handoff and closed-loop deployment to a 2.2B student. It scored 15 → 41 → 42 successes on 100 separate evaluation starts.

We ran this early five-task experiment on a local 24 GB RTX 4090 on December 8–9. See the [replication](mindpi-replication-20261211.md) for additional layouts and the [matched-budget study](mindpi-control-20261211.md#separate-500m-check) for demonstration controls.

## Inputs and results

- `docs/assets/mindpi-multitask-20261208/final_report.json` (8-demo + OPD round)
- `docs/assets/mindpi-multitask-20261208/lowdata_report.json` (2-demo + OPD sample-efficiency curve)
- `docs/assets/mindpi-multitask-20261208/report_8demo_capped.json` (8-demo capped-weight ablation)
- Runners: `scripts/run_mindpi_multitask_opd.py`, `scripts/run_mindpi_lowdata_opd.py`

The [follow-up evaluation](mindpi-replication-20261211.md) tests the same two-demo checkpoints on 50 more layouts and compares two ways to use 48 additional training labels. Each task has its own action head. All fits use seed 7.

---

## 1. Experimental Setup

- **Teacher (Non-PEAR Qwen VLA):** `EmberNoWeither/MindPI_OXEMix_LIBERO_Finetuned` (rev `e139df5c`, built on `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281ec` + 776M FP32 DiT 16-step flow action expert; `VLAFlow` @ `0343ee3d`). Produces `K=2` independent flow draws (`[2, 16, 7]` native LIBERO OSC actions) per queried state (`~169 ms` per `K=2` pair on RTX 4090, `12.23 GB` peak VRAM).
- **Student:** Frozen `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (`4cde9d20`, `2,507`-dim current-only VLM+proprio feature, `1.10 GB` VRAM) + `NativeChunkHead` (`hidden=128`, `min_std=0.05`, `2,000` AdamW updates on CPU, seed 7). Runs **100% unassisted** at **`~51–55 ms/decision`** on RTX 4090.
- **Expanded 5-Task / 3-Suite LIBERO Benchmark (`130` strictly disjoint fresh random-init MuJoCo starts):**
  - `object1_cream_cheese` (`libero_object:1`, horizon `280`): *pick up the cream cheese and place it in the basket*
  - `object0_soup` (`libero_object:0`, horizon `280`): *pick up the alphabet soup and place it in the basket*
  - `object2_salad_dressing` (`libero_object:2`, horizon `280`): *pick up the salad dressing and place it in the basket*
  - `spatial0_bowl_between` (`libero_spatial:0`, horizon `220`): *pick up the black bowl between the plate and the ramekin and place it on the plate*
  - `goal0_open_middle_drawer` (`libero_goal:0`, horizon `300`): *open the middle drawer of the cabinet*
  - **Disjoint splits per task:** `TRAIN` (`8` starts: seeds `5000–5007`), `PRACTICE` (`8` starts: seeds `7000–7007`), `EVAL` (`10` untouched held-out starts: seeds `6000–6009`, `50` eval episodes per method).
- **OPD Protocol:** Each branch (`MSE` and `NLL`) rolls out its own demos-only student unassisted on the `8` fresh `PRACTICE` starts. On every failing practice episode, up to `3` evenly spaced student-visited states are labeled by `MindPI` (`K=2` flow draws). Fresh heads are retrained on `demos + own-policy corrections` with `75%` aggregate demo anchor mass (`demo_to_correction=3.0`) and fixed warmstart feature calibration (never refit on eval or corrections).

---

## 2. Headline Sample-Efficiency Result: 2 Demos + 1 OPD Round vs. 8 Demos (50 Held-Out Starts)

| Task (LIBERO Suite) | MindPI Teacher (`8` train) | Untrained | **2-Demo MSE** | **2-Demo + OPD MSE** | **2-Demo NLL** | **2-Demo + OPD NLL** | 8-Demo MSE | 8-Demo NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `object1_cream_cheese` (`object:1`) | `8/8` | `0/10` | `10/10` | `10/10` (`+0`) | `10/10` | `10/10` (`+0`) | `7/10` | `7/10` |
| `object0_soup` (`object:0`) | `8/8` | `0/10` | `4/10` | `2/10` (`+9`) | `5/10` | `4/10` (`+3`) | `7/10` | `9/10` |
| `object2_salad_dressing` (`object:2`) | `8/8` | `0/10` | `6/10` | `8/10` (`+3`) | `5/10` | **`10/10`** (`+12`) | `9/10` | `10/10` |
| `spatial0_bowl_between` (`spatial:0`) | `8/8` | `0/10` | `5/10` | `8/10` (`+12`) | `6/10` | **`8/10`** (`+12`) | `3/10` | `7/10` |
| `goal0_open_middle_drawer` (`goal:0`) | `8/8` | `0/10` | `1/10` | `1/10` (`+21`) | `2/10` | **`8/10`** (`+21`) | `3/10` | `9/10` |
| **Aggregate (5 tasks / 3 suites)** | **`40/40` (100%)** | **`0/50` (0%)** | **`26/50` (52%)** | **`29/50` (58%)** | **`28/50` (56%)** | **`40/50` (80%)** | **`29/50` (58%)** | **`42/50` (84%)** |

*(Parentheses show student-visited MindPI correction states added during the OPD round. Total labeled states across all 5 tasks: `2-Demo` = `76` demo states; `2-Demo + OPD NLL` = `76 + 48 = 124` states; `8-Demo` = `314` demo states.)*

### Key Takeaways from the Low-Data (`2`-Demo) OPD Study
1. **Huge OPD jump with 2-draw NLL (`+24 pp`, `28/50 → 40/50`) vs. weak OPD gain with MSE (`+6 pp`, `26/50 → 29/50`):**
   - On `goal0_open_middle_drawer` (`libero_goal`), **`2-Demo + OPD NLL` jumped `2/10 → 8/10` (`+60 pp`)** from `21` student-visited corrections, while `OPD-MSE` stayed stuck at `1/10 → 1/10`.
   - On `object2_salad_dressing`, **`2-Demo + OPD NLL` jumped `5/10 → 10/10` (`+50 pp`, 100%)** from `12` corrections.
   - On `spatial0_bowl_between`, **`2-Demo + OPD NLL` jumped `6/10 → 8/10` (`+20 pp`)** from `12` corrections.
2. **Label budget.** Two demos per task plus NLL corrections reached **40/50** using 124 labeled states (76 demo + 48 correction). Eight demos per task reached **42/50** using 314 states. The first recipe used 60.5% fewer labeled states and scored four percentage points lower. This comparison does not establish equivalent performance or isolate the effect of how the extra labels were chosen.

---

## 3. Full 8-Demo + OPD Results (50 Held-Out Starts)

| Task (LIBERO Suite) | Demo States | Demos-MSE | OPD-MSE (`ratio=3.0`) | OPD-MSE (capped) | **Demos-NLL** | **OPD-NLL (`ratio=3.0`)** | OPD-NLL (capped) | Student p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `object1_cream_cheese` | `68` | `7/10` | `2/10` (`+18`) | `2/10` | `7/10` | **`9/10`** (`+9`) | `8/10` | `54.2 ms` |
| `object0_soup` | `74` | `7/10` | `8/10` (`+9`) | `7/10` | **`9/10`** | `8/10` (`+3`) | `6/10` | `54.5 ms` |
| `object2_salad_dressing` | `62` | `9/10` | `9/10` (`+3`) | `7/10` | **`10/10`** | `9/10` (`+3`) | `9/10` | `54.3 ms` |
| `spatial0_bowl_between` | `44` | `3/10` | `5/10` (`+15`) | `5/10` | **`7/10`** | **`7/10`** (`+9`) | `6/10` | `51.7 ms` |
| `goal0_open_middle_drawer` | `66` | `3/10` | `5/10` (`+15`) | `7/10` | `9/10` | `9/10` (`+12`) | **`10/10`** | `51.2 ms` |
| **Aggregate (5 tasks)** | **`314`** | **`29/50` (58%)** | **`29/50` (58%)** | **`28/50` (56%)** | **`42/50` (84%)** | **`42/50` (84%)** | **`39/50` (78%)** | **`~53 ms`** |

### Key Takeaways from the High-Data (`8`-Demo) Study
1. **2-draw NLL beats 1-draw MSE by `+26 pp` (`42/50 = 84%` vs `29/50 = 58%`)** on identical demos, with the largest margins on `libero_spatial` (`+40 pp`) and `libero_goal` (`+60 pp`).
2. **Aggregate success was unchanged after corrections.** NLL gained six starts and lost six. MSE gained eleven and lost eleven. On cream cheese, NLL rose from 7/10 to 9/10 while MSE fell from 7/10 to 2/10.
3. **Replay weighting.** NLL scored 42/50 at 75% demonstration weight and 39/50 with the per-state cap. The capped ratio is an aggregate group weight. When it equals the demo count divided by the correction count, every state has equal weight. These runs did not measure gradient variance or establish why the scores differed.
