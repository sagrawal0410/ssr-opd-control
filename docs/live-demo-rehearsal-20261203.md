# Live poster rehearsal on fresh LIBERO starts

**December 3, 2026 · LIBERO Object1 · SmolVLM2-2.2B on RTX 4090 · PEAR-27B on L40S**

The [interactive demo](demo/README.md) replays the 50-minute session with 200 additional practice layouts (1000–1199). Run the following from the repository root with Python 3.11 or newer.

```bash
python3 scripts/present_demo.py --check
python3 scripts/present_demo.py
```

The read-only browser session includes six robot videos and 3,989 events between the recorded start and end. The [full event stream](assets/live-demo-rehearsal-20261203-fresh/dashboard/events.jsonl) includes 4,264 events with setup and shutdown telemetry. To collect new episodes, follow the [hardware guide](../live_demo/SETUP_LIVE_RUN.md).

## What the deployment gate selected

| Stage | Gate starts 10–29 | Report starts 30–49 | Head in control |
|---|---:|---:|---|
| Initial student | 5/20 | 5/20 | `warm18` |
| Round 1 | 15/20 | 16/20 | `fresh_u1600_s7` |
| Round 6 | 15/20 | 16/20 | Round 1 head retained |

The dashboard combines gate and report counts, giving **10/40 → 31/40**. Only the gate starts determine deployment. The report starts have prior development use. The 200 extra layouts were for practice, and repeated practice episodes can share a layout.

- **Round 1.** The student solved one of eight initial practice episodes. PEAR supplied six corrections alongside 18 demonstration states. The two candidates solved 10 and 15 of the 20 gate starts. The winning head gained 11 and lost one relative to the initial head. The round took 13 minutes.
- **Round 6.** PEAR completed a demonstration on layout 1002 in 142 native steps, adding ten states. The new 34-state pool produced two candidates scoring 3/20 and 0/20. Neither cleared the gate. The dashboard retained the previous report count without another evaluation.
- **Session.** The loop ended after four consecutive steady rounds. It recorded 384 practice episodes, including 19 successes in the last 20, and 42 teacher calls with no failed calls. Of 5,315 student inferences, 95.9% finished within 100 ms.

[Session checks](assets/live-demo-rehearsal-20261203-fresh/receipts/check_feed.txt) · [Round log](assets/live-demo-rehearsal-20261203-fresh/receipts/rounds.jsonl) · [Round 1 gate](assets/live-demo-rehearsal-20261203-fresh/receipts/r1_gate.json) · [Round 6 gate](assets/live-demo-rehearsal-20261203-fresh/receipts/r6_gate.json) · [Configuration](assets/live-demo-rehearsal-20261203-fresh/receipts/live_config.json)

## Earlier sessions

The [initial 120-minute rehearsal](https://github.com/sagrawal0410/ssr-opd-control/blob/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/live-demo-rehearsal-20261203.md) used different practice starts. It exposed issues with failed-label retries, disk growth, concurrent evaluation and the display of negative losses. Its [nine videos and measurements](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/assets/live-demo-rehearsal-20261203) are archived separately. The [December 2 poster experiment](full-system-4090-results.md) used a B200 for PEAR and had a separate learning curve.
