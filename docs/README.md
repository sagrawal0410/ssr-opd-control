# Act on the Fly · Documentation

[Project home](../README.md) · [Reproduce on CPU](public-experiment.md) · [Present the demo](demo/README.md) · [Poster figures](poster/README.md)

## Choose an experiment

| Question | Study | Evidence |
|---|---|---|
| Can training share the control GPU? | [RTX 4090 design](full-system-4090.md) | [Scheduling and energy](full-system-4090-results.md) |
| When should a student replace the active policy? | [PEAR rehearsal](live-demo-rehearsal-20261203.md) | [Deployment decisions](assets/live-demo-rehearsal-20261203-fresh/receipts/rounds.jsonl) |
| Does the recipe work on more tasks? | [MindPI learning loop](mindpi-poster-20261211.md) | [Matched robot clips](mindpi-poster-20261211.md#two-matched-robot-replays) |
| Are corrections worth the labels? | [Five-task comparisons](mindpi-control-20261211.md) | [PDF](assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) · [250 paired starts](assets/mindpi-control-20261211/fresh-250.csv) |
| What changes with a smaller student? | [500M study](mindpi-multitask-opd-20261208.md) | [Independent layouts](mindpi-replication-20261211.md) |

The December 2 poster measurements and December 3 rehearsal used separate PEAR runs. The MindPI extension changes the teacher and action representation. Keep the studies separate when reporting results.

## Implementation

- [Script guide](../scripts/README.md) covers training, evaluation, figure generation and the deployment gate.
- [Live setup](../live_demo/SETUP_LIVE_RUN.md) describes LIBERO, the student GPU, the remote teacher and the dashboard.
- [Scheduler](edge_scheduler.md) includes a small CPU example. See also the [design](scheduler_design.md), [workflow](experiment-workflow.md) and [hardware checks](hardware-validation.md).
- [Data guide](assets/README.md) maps the committed inputs to their experiments. For additional context see [hardware ablations](orcd-runbook-r1-r7-results.md) and [simulation checks](opd-sim-results.md).

## Development

```bash
uv sync --locked --python 3.11 --extra dev --extra vlm
uv run --extra dev --extra vlm python -m pytest -q
```

[CI](../.github/workflows/tests.yml) runs the public experiment, verifies the recording, runs the test suite and checks lint against the historical per-file limits.

## Earlier work

The [December 11 snapshot](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82) preserves the [complete experiment log](https://github.com/sagrawal0410/ssr-opd-control/blob/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/experiment-log.md), [older videos and checkpoints](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/assets), preliminary reports and unsuccessful runs. Use that revision when following the archived instructions. The current CPU experiment and poster replay are self-contained.
