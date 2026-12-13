# Source map

[Project home](../README.md) · [Run an experiment](../scripts/README.md) · [Study guide](../docs/README.md)

## Follow a robot decision

| Stage | PEAR | MindPI |
|---|---|---|
| Run the policy in LIBERO | [Macro actions](../scripts/simple_vlm_experiment.py) | [Native action sequences](../scripts/mindpi_poster_rollouts.py) |
| Select teacher requests | [Laplace scoring](../experiments/real/tier_requests.py) | [Practice states and scoring](../scripts/mindpi_poster_learning.py) |
| Fit a candidate | [Training loop](../scripts/simple_opd_train.py) and [distributional head](ssr_opd/vlm_comparison.py) | [Collection and fitting](../scripts/run_mindpi_poster.py) and [action head](../scripts/mindpi_poster_learning.py) |
| Decide what to deploy | [Closed-loop gate](../experiments/real/gate_decide.py) | [Gate and scoring](../scripts/mindpi_poster_learning.py) |

The student acts alone in scored episodes. Teacher queries supply labels for later fits. The [laptop experiment](../scripts/run_public_experiment.py) starts at the fitting stage and uses stored PEAR features.

## Python packages

- [ssr_opd](ssr_opd/) contains the robot interfaces, policies, losses and rollout utilities.
- [edge_scheduler](edge_scheduler/) implements timing, budgets and candidate scheduling. The [RTX 4090 replay benchmark](../experiments/real/stress_test.py) uses its [resource gate](edge_scheduler/resource_gate.py).
- [opd_control](opd_control/) provides the [experimental control handoff](opd_control/handoff/controller.py) and interfaces for scheduler tests.
- [opd_sim](opd_sim/) is a [synthetic simulator](../docs/design/opd-sim-results.md) for screening training strategies before running LIBERO.

Install the packages with `uv sync --locked` from the repository root. For the full test environment, see [development](../docs/README.md#development).
