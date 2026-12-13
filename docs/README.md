# Act on the Fly

[Home](../README.md) · [Laptop experiment](public-experiment.md) · [Demo and presenter notes](demo/README.md) · [Poster figures](poster/README.md)

## Read the results

| Study | What it measures | Data |
|---|---|---|
| [PEAR on Object1](full-system-4090-results.md) | Two rounds of teacher feedback and closed-loop deployment | [Learning curve](assets/full-system-4090/live/rounds.jsonl) |
| [Scheduling on the RTX 4090](full-system-4090-results.md#scheduling-and-energy) | Latency, training throughput and power under replay | [Stress test](assets/full-system-4090/stress/stress_summary.json) |
| [MindPI on five tasks](mindpi-poster-20261211.md) | The same selection and deployment rules with a native-action student | [Round scores](assets/mindpi-poster-20261211/results.json) |
| [MindPI at equal label budgets](mindpi-control-20261211.md) | Corrections versus extra demonstrations on 250 fresh starts | [Results PDF](assets/mindpi-control-20261211/MindPI-OPD-validation.pdf) |
| [500M student](mindpi-multitask-opd-20261208.md) | Supervised MSE and two-draw distributional distillation | [Replication on new layouts](mindpi-replication-20261211.md) |

The [interactive dashboard](../live_demo/README.md) replays a separate [December 3 PEAR rehearsal](live-demo-rehearsal-20261203.md). Its deployment scores differ from the December 2 poster experiment. The MindPI experiments change both the teacher and the action representation, so the two studies cannot rank teachers directly.

## Run an experiment

- **Laptop.** [Reproduce the report and train 26 action heads](public-experiment.md) on saved features, or [replay the robot session](demo/README.md#live-laptop-demo). Both use files in this checkout.
- **GPU.** Follow the [PEAR setup](../live_demo/SETUP_LIVE_RUN.md) and [experiment plan](full-system-4090.md), or the [MindPI instructions](mindpi-poster-20261211.md#reproducing-the-run). New simulations need weights, LIBERO and the study-specific software versions.
- **Implementation.** Use the [source map](../src/README.md) for the models, [script guide](../scripts/README.md) for commands and [data index](assets/README.md) for archived inputs.

## Development

From the repository root, run the same CPU tests as [GitHub Actions](../.github/workflows/tests.yml).

```bash
uv sync --locked --python 3.11 --extra dev --extra vlm
PYTHONPATH=src:scripts:. .venv/bin/python -m pytest -q
```

The development environment uses Transformers 4.x. Keep it separate from the [PEAR student runtime](../live_demo/SETUP_LIVE_RUN.md#2-prerequisites-both-machines), which used Transformers 5.22.2 and PyTorch 2.13.0+cu130. Re-encoding with different versions can change the policy's inputs.

## Earlier experiments

[Design and prototypes](design/README.md) · [Hardware ablations](orcd-runbook-r1-r7-results.md) · [Earlier PEAR comparisons](orcd-final-results-summary.md)

The [December 11 archive](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82) keeps the [experiment log](https://github.com/sagrawal0410/ssr-opd-control/blob/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/experiment-log.md), [older checkpoints and videos](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/assets) and preliminary results. Use that revision when following historical instructions.
