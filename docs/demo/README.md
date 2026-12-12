# Present Act on the Fly

[Watch the 75-second film](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4) · [Download the MP4](https://raw.githubusercontent.com/sagrawal0410/ssr-opd-control/4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4) · [Results brief](../assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) · [Project home](../../README.md)

[![Play the captioned robot demo](preview.jpg)](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4)

The film has on-screen captions and no audio track, so you can narrate it at a poster session. All robot footage is from LIBERO simulation. The PEAR rehearsal, the scheduling replay and the MindPI study are distinct experiments.

## Before the session

From the repository root, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands once with internet access. Keep the checkout and dependency cache on the presentation laptop.

```bash
uv run scripts/run_public_experiment.py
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
| 0:00 | Can a robot learn from mistakes while sharing one GPU between training and control? |
| 0:06 | Watch the wrist camera. The student holds the cream cheese but tips the basket and times out. |
| 0:14 | We ask PEAR for two actions at each uncertain state and train a small action head alongside demonstration replay. |
| 0:21 | Each candidate has to beat the current head by two successes. Round one cleared that bar. Round six failed it. |
| 0:29 | Here is the deployed student on a different start. It completes the task without calling PEAR. |
| 0:36 | In a separate 4090 replay test, scheduling reduced deadline misses from 45% to 5% while preserving most training throughput. |
| 0:43 | We then used MindPI as the teacher. On this identical start the initial policy timed out and the updated policy succeeded. |
| 0:52 | The opposite happened with salad dressing. One video can hide a regression, so we compared the policies across five tasks. |
| 1:01 | The full loop solved 128 of 250 fresh starts. Extra demonstrations solved 121. The difference was too uncertain to credit corrections alone. |
| 1:10 | The code, recorded trials and a CPU training experiment are on GitHub. |

## Evidence and regeneration

- [Rehearsal round log](../assets/live-demo-rehearsal-20261203-fresh/receipts/rounds.jsonl) and [six camera recordings](../assets/live-demo-rehearsal-20261203-fresh/dashboard/videos/). The poster’s earlier [December 2 run](../full-system-4090-results.md) used a different teacher host and produced different scores.
- [GPU scheduling measurements](../assets/full-system-4090/stress/stress_summary.json). The desktop RTX 4090 replay used archived observations and replayed teacher latencies.
- [MindPI video checks](../assets/mindpi-poster-20261211/replays.json). The matched examples are from the earlier 100 layouts. The final chart uses [250 fresh layouts](../mindpi-control-20261211.md). The film holds the final image after a trajectory ends.

Regenerate the film with `uv run scripts/render_project_demo.py`. The script writes `results/act-on-the-fly.mp4` using the bundled Source Sans 3 [font](../../live_demo/static/fonts/OFL.txt), Pillow and FFmpeg. To paste the video into a LaTeX report using `hyperref`, use the following line.

```tex
\href{https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@4090640bab682ba9d95a87174b8ce9de38e126d6/docs/demo/act-on-the-fly.mp4}{Act on the Fly: 75-second robot demo}
```
