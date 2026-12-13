# Experiment data

[Study guide](../README.md) · [Training recipe](../public-experiment.md)

| Data | Purpose |
|---|---|
| [MindPI control](mindpi-control-20261211/) | Fresh 250-start comparison, additional controls, report and figures |
| [MindPI 500M](mindpi-multitask-20261208/) | Initial study and [replication on new layouts](mindpi-replication-20261211/) |
| [MindPI poster protocol](mindpi-poster-20261211/) | Earlier 100 layouts and paired robot recordings |
| [PEAR full system](full-system-4090/) | RTX 4090 scheduling, training, gate and compression measurements |
| [Poster rehearsal](live-demo-rehearsal-20261203-fresh/) | Events and six camera clips for the interactive replay |
| [RTX 4090 profile](simple-handoff/) | Recorded inference timings and replay costs for the two student sizes |
| [Hardware comparisons](orcd-runbook-r1-r7/) | Earlier R1–R7 experiments on MIT ORCD |
| [Budget sweep](multi-budget-opd/README.md) | PEAR training inputs, learning curves and initial policy for the GPU runs |
| [Rescue experiments](handoff-rescue-opd/README.md) | Student-visited evaluation features and failure analyses |

The [500M example](base-vlm-opd500-demo/) and [2.2B example](simple-opd-2.2b/) contain policies and inputs for the standalone robot checks.

The CPU runner uses the 500M features from `multi-budget-opd/warm/` and `multi-budget-opd/budget50/`. It evaluates on a separate subset of `handoff-rescue-opd/phase5a/500m-pool-features.pt`. Each benchmark summary describes its original experiment.

The [complete archive](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/assets) retains earlier clips, model variants and manifests. Paths in historical manifests refer to that snapshot. To inspect archived checkpoints, download the files at that revision rather than mixing them with current inputs.
