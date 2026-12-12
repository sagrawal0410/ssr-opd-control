# Experiment data

[Study guide](../README.md) · [Training recipe](../public-experiment.md)

| Data | Purpose |
|---|---|
| [MindPI control](mindpi-control-20261211/) | Fresh 250-start comparison, additional controls, report and figures |
| [MindPI poster protocol](mindpi-poster-20261211/) | Earlier 100 layouts and paired robot recordings |
| [PEAR full system](full-system-4090/) | RTX 4090 scheduling, training, gate and compression measurements |
| [Poster rehearsal](live-demo-rehearsal-20261203-fresh/) | Events and six camera clips for the interactive replay |
| [Budget sweep](multi-budget-opd/README.md) | PEAR training inputs, learning curves and initial policy for the GPU runs |
| [Rescue experiments](handoff-rescue-opd/README.md) | Student-visited evaluation features and failure analyses |

The CPU runner uses the 500M features from `multi-budget-opd/warm/` and `multi-budget-opd/budget50/`. It evaluates on a separate subset of `handoff-rescue-opd/phase5a/500m-pool-features.pt`. Each benchmark summary describes its original experiment.

The [complete archive](https://github.com/sagrawal0410/ssr-opd-control/tree/5112f0ac86cecf7bd74ef18ef4d5cafcb9099e82/docs/assets) retains earlier clips, model variants and manifests. Paths in historical manifests refer to that snapshot. To inspect archived checkpoints, download the files at that revision rather than mixing them with current inputs.
