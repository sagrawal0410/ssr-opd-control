# Present Act on the Fly

[Watch the 90-second film](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4) · [Download the MP4](https://raw.githubusercontent.com/sagrawal0410/ssr-opd-control/9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4) · [Results brief](../assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) · [Project home](../../README.md)

[![Play the captioned robot demo](preview.jpg)](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4)

The 90-second 1080p film is silent for live narration. It opens with a PEAR-trained student on the cream cheese task, then shows what changed with MindPI across five LIBERO tasks. The interactive replay below uses the PEAR rehearsal.

[Watch the original camera clips](paired/README.md) · [Open the 250 paired results](../assets/mindpi-control-20261211/fresh-250.csv)

## Before the session

From the repository root, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands once with internet access. Keep the checkout and dependency cache on the presentation laptop.

```bash
uv run --locked scripts/run_public_experiment.py --quick
python3 scripts/present_demo.py --check
```

The first command fits three heads on CPU and rebuilds the published comparisons. The second checks the recorded session and six MP4 clips. Keep `docs/demo/act-on-the-fly.mp4` available as the offline backup.

## Live laptop demo

1. **Start the interactive replay.** Run `python3 scripts/present_demo.py`. The local dashboard opens at the first practice video. The timeline advances at 60× while videos play at normal speed. Select a chapter to pause the timeline there.
2. **Show the failure.** Choose **Practice**. The warm-start student can grasp the box yet still miss the placement. It solved only one of eight practice starts in the first batch.
3. **Show the decision.** Choose **Training**, then **Deployment**. The first pool contained 18 demonstration states and six student-state corrections. On the same 20 validation starts the current head solved 5 and the winning head solved 15. The new head solved 16 of 20 separate report starts. The practice and report videos show different starts.
4. **Show why we test candidates.** Choose **Final gate**. The new heads solved only 3 and 0 of those 20 validation starts. The gate kept the 15/20 head. This is a recording of the December 3 rehearsal.
5. **Fit the heads live.** In another terminal run the command below and advance with Enter. This trains actual 500M policy heads on the laptop using archived PEAR labels and frozen features. Compare the final two arms. Both get 32 training states. Lower position error can coexist with worse gripper agreement. These open-loop metrics cannot establish how often the robot completes a task.

```bash
uv run --offline scripts/run_public_experiment.py --present
```

Use Ctrl+C in the dashboard terminal to stop playback. If the browser does not open automatically, use the printed localhost address. To collect new rollouts with the student and teacher running, use the [GPU setup and preflight guide](../../live_demo/SETUP_LIVE_RUN.md). The public commands make no teacher requests.

## Talk track for the video

| Time | What to say |
|---|---|
| 0:00 | Can a robot learn from its mistakes? |
| 0:05 | PEAR trained this student. On start 30, the original student misses the box. After six corrections the student places it in the basket at step 110. |
| 0:12 | We use uncertainty to choose states from failed attempts. We fit a new head to teacher samples, then require two extra successes on 20 selection starts before switching. |
| 0:21 | In a separate two-round PEAR study, the student solved 5, then 13, then 17 of 20 development starts. We retained six corrections alongside the original 18 demonstration states. |
| 0:29 | We switched teachers to test five tasks. Here the 2.2B student learns from both MindPI demonstrations and corrections. |
| 0:36 | In a separate 500M study, corrections solved 75 of 100 starts against 67 with extra demonstration labels at the same budget. |
| 0:42 | For the 2.2B comparison, both pools include 242 demonstration states. We spend the remaining 57 labels on extra demonstration states or student-state corrections. |
| 0:47 | Both lift the cream cheese. The student on the right overshoots, even though it wins more often across all 50 layouts. |
| 0:53 | Watch the soup can. This time the demos-only gripper closes on air. |
| 0:59 | The student trained with corrections lifts the dressing. This task shows its largest gain across layouts. |
| 1:05 | Both lift the bowl. The left student tips it at the rim. |
| 1:11 | The drawer reverses the result. Demos alone solved 23 starts against 11 for distributional OPD. |
| 1:17 | On 250 fresh starts the 2.2B student went from 22 successes to 128. Uniform demo replay reached 121 and weighted demos led with 148. |
| 1:26 | Scan the code for the experiment and results. |

## What the film shows

- **PEAR footage.** The comparison uses the [original student](../assets/multi-budget-opd/demos/22b-nll-warm-val30.mp4) and the [first deployed rehearsal head](../assets/live-demo-rehearsal-20261203-fresh/dashboard/videos/trial-30-5.mp4) on the same start. The [rehearsal](../live-demo-rehearsal-20261203.md) recorded a successful placement in 110 native steps. The following wrist view is from that rollout.
- **PEAR learning curve.** The [two-round poster study](../assets/full-system-4090/live/rounds.jsonl) used starts 10–29 for deployment and 30–49 for development reporting. The latter had prior use. The six corrections are retained training states. Failed demonstrations also consumed teacher calls.
- **MindPI.** The [cream cheese example](../assets/mindpi-poster-20261211/replays.json) uses start 9400. The [500M comparison](../mindpi-control-20261211.md#separate-500m-check) used different starts and training settings from the 2.2B study.
- **Five tasks.** Each [matched example](paired/README.md) uses the lowest fresh seed on which outcomes differed. The brackets mark the target at reset. Playback speed varies by task. Each pair runs in sync until the first success, then cuts to both actual final frames. The counters show native simulator steps.
- **2.2B results.** The [full study](../mindpi-control-20261211.md) covers 50 fresh starts per task, including those where the students agreed. The same demonstration examples produced different outcomes under different replay weights.

## Rebuild and cite

Regenerate the film with `uv run scripts/render_project_demo.py`. The script writes `results/act-on-the-fly.mp4` using the bundled Source Sans 3 [font](../../live_demo/static/fonts/OFL.txt), Pillow, FFmpeg and qrcode. Add `--preview results/preview.jpg` to export the cover. To paste the video into a LaTeX report using `hyperref`, use the following line.

```tex
\href{https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@9ee31a2386eb4e74bf9bbb2dbb850f6b10fda9a7/docs/demo/act-on-the-fly.mp4}{Act on the Fly: 90-second robot demo}
```
