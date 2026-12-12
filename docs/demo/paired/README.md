# Paired LIBERO rollouts

Each pair shows the lowest seed where the two students had different outcomes in the [250 paired starts](../../assets/mindpi-control-20261211/fresh-250.csv). These examples illustrate behavior. Use the full CSV for success rates.

Both [gate-selected students](../../assets/mindpi-control-20261211/policies.json) ran without teacher assistance. `demos.mp4` used demonstrations alone and `opd.mp4` used demonstrations plus MindPI corrections. The original clips show front and wrist views at 20 fps, starting with the initial observation.

| Task | Seed | Demos only | Demos + OPD |
|---|---:|---:|---:|
| Cream cheese | 10000 | Success at 128 | Timeout at 280 |
| Alphabet soup | 10002 | Timeout at 280 | Success at 136 |
| Salad dressing | 10004 | Timeout at 280 | Success at 110 |
| Bowl onto plate | 10001 | Timeout at 220 | Success at 71 |
| Open middle drawer | 10004 | Success at 207 | Timeout at 300 |

Initial observations, checkpoint hashes, native outcomes and step counts match the linked records.

## Warm start vs. round two

The separate [cream cheese replay on seed 9400](../../assets/mindpi-poster-20261211/replays.json) shows the warm start timing out after 280 steps (`warmstart/warm.mp4`) and round two succeeding at step 120 (`warmstart/opd.mp4`). Round two added both demonstrations and corrections, so this comparison cannot isolate the effect of OPD.
