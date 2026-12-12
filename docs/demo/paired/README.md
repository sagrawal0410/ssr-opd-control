# Paired LIBERO rollouts

Each pair shows the lowest seed where the two students had different outcomes in the [250 paired starts](../../assets/mindpi-control-20261211/fresh-250.csv). These examples illustrate behavior. Use the full CSV for success rates.

Both [gate-selected students](../../assets/mindpi-control-20261211/policies.json) ran without teacher assistance. `demos.mp4` used demonstrations alone and `opd.mp4` used demonstrations plus MindPI corrections. The original clips show front and wrist views at 20 fps, starting with the initial observation.

| Task | Seed | Demos only | Distributional OPD |
|---|---:|---:|---:|
| Cream cheese | 10000 | [Success at 128](object1_cream_cheese/demos.mp4) | [Timeout at 280](object1_cream_cheese/opd.mp4) |
| Alphabet soup | 10002 | [Timeout at 280](object0_soup/demos.mp4) | [Success at 136](object0_soup/opd.mp4) |
| Salad dressing | 10004 | [Timeout at 280](object2_salad_dressing/demos.mp4) | [Success at 110](object2_salad_dressing/opd.mp4) |
| Bowl onto plate | 10001 | [Timeout at 220](spatial0_bowl_between/demos.mp4) | [Success at 71](spatial0_bowl_between/opd.mp4) |
| Open middle drawer | 10004 | [Success at 207](goal0_open_middle_drawer/demos.mp4) | [Timeout at 300](goal0_open_middle_drawer/opd.mp4) |

Initial observations, checkpoint hashes, native outcomes and step counts match the linked records.

## Warm start vs. round two

The separate [cream cheese replay on seed 9400](../../assets/mindpi-poster-20261211/replays.json) shows the warm start timing out after 280 steps ([video](warmstart/warm.mp4)) and round two succeeding at step 120 ([video](warmstart/opd.mp4)). Round two added both demonstrations and corrections, so this comparison cannot isolate the effect of OPD.
