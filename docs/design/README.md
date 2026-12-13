# Design studies and prototypes

[Measured PEAR results](../full-system-4090-results.md) · [Five-task MindPI study](../mindpi-control-20261211.md) · [All experiments](../README.md)

These notes cover the alternatives we considered before the final robot experiments. In particular, the prototype handoff can transfer control during an episode. The poster system instead uses uncertainty to request training labels after practice and evaluates each student without help.

| Question | Guide |
|---|---|
| How does an operation fit between inference calls? | [Scheduler quickstart](edge_scheduler.md) and [design notes](scheduler_design.md) |
| How could a teacher take over the robot? | [Controller contract and tests](handoff.md) |
| Which strategies should we try in LIBERO? | [Synthetic experiments](opd-sim-results.md) |
| How were the hardware experiments designed? | [Workflow](experiment-workflow.md) and [validation plan](hardware-validation.md) |

For the completed hardware comparisons, see [R1–R7](../orcd-runbook-r1-r7-results.md).
