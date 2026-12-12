# Present Act on the Fly

[Watch the 75-second film](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@c990d59be4ac7288456ff8d7177b97f83fba7fe8/docs/demo/act-on-the-fly.mp4) · [Download the MP4](https://raw.githubusercontent.com/sagrawal0410/ssr-opd-control/c990d59be4ac7288456ff8d7177b97f83fba7fe8/docs/demo/act-on-the-fly.mp4) · [Results brief](../assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) · [Project home](../../README.md)

[![Play the captioned robot demo](preview.jpg)](https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@c990d59be4ac7288456ff8d7177b97f83fba7fe8/docs/demo/act-on-the-fly.mp4)

The 1080p film is silent for live narration. It opens with the same robot failing and then succeeding in LIBERO, followed by five side-by-side comparisons at a matched label budget. The interactive poster replay below uses a separate PEAR rehearsal.

[Watch the original camera clips](paired/README.md) · [Open the 250 paired results](../assets/mindpi-control-20261211/fresh-250.csv)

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
| 0:00 | Can a robot learn from its mistakes? |
| 0:05 | Same scene, same box. With two demonstrations the student misses. After two rounds of training, it places the box on its own. |
| 0:12 | Laplace uncertainty helps us select states from failed attempts. MindPI shows two possible actions. We train a new head and require two extra successes on 20 paired starts before deploying it. |
| 0:21 | In a separate RTX 4090 replay, scheduling cut deadline misses from 45% to 5% while retaining 90% of training throughput. |
| 0:27 | Both training pools share 242 demonstration labels. For the remaining 57 we compare extra demonstrations with corrections on student states. |
| 0:32 | Both lift the cream cheese. The student on the right overshoots, even though it wins more often across all 50 layouts. |
| 0:38 | Watch the soup can. This time the demos-only gripper closes on air. |
| 0:44 | The student trained with corrections lifts the dressing. This task shows its largest gain across layouts. |
| 0:50 | Both lift the bowl. The left student tips it at the rim. |
| 0:56 | The drawer reverses the result. Demos alone solved 23 starts against 11 for mixed training. |
| 1:02 | On 250 fresh starts the updated student solved 128, up from 22. Demos alone solved 121. The difference between 128 and 121 is inconclusive. |
| 1:11 | Scan the code for recordings, results and the CPU experiment. |

## What the film shows

- The opening [cream cheese comparison](../assets/mindpi-poster-20261211/replays.json) uses seed 9400. The second student received both demonstrations and corrections. Neither policy called the teacher during evaluation.
- The [GPU measurements](../assets/full-system-4090/stress/stress_summary.json) use archived observations and replayed PEAR latencies on a desktop RTX 4090.
- Each of the five [matched examples](paired/README.md) uses the lowest fresh seed on which outcomes differed. The brackets identify the target at reset. Playback speed varies by task. Each pair runs in sync until the first success, then cuts to both actual final frames. The counters show native simulator steps.
- The [full study](../mindpi-control-20261211.md) reports 50 fresh starts per task, including those where the students agreed. The final chart compares mixed training against uniform demo replay. A separate weighted demo control solved 148 of 250.

## Rebuild and cite

Regenerate the film with `uv run scripts/render_project_demo.py`. The script writes `results/act-on-the-fly.mp4` using the bundled Source Sans 3 [font](../../live_demo/static/fonts/OFL.txt), Pillow, FFmpeg and qrcode. Add `--preview results/preview.jpg` to export the cover. To paste the video into a LaTeX report using `hyperref`, use the following line.

```tex
\href{https://cdn.jsdelivr.net/gh/sagrawal0410/ssr-opd-control@c990d59be4ac7288456ff8d7177b97f83fba7fe8/docs/demo/act-on-the-fly.mp4}{Act on the Fly: 75-second robot demo}
```
