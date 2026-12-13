# Candidate training configurations

[`fit_arm.py`](../fit_arm.py) reads these JSON files. Choose a directory for the study you are reproducing.

- [`live/`](live/) contains the poster's deployment candidates. [`F_fair/`](F_fair/) compares demonstrations with corrections using the same training recipe. See the [RTX 4090 protocol](../../../docs/full-system-4090.md).
- `R1_gate/` through `R5_replay/` contain the earlier [hardware validation comparisons](../../../docs/design/hardware-validation.md). Their `baseline.json` files specify each reference configuration.
- [`final/`](final/) contains the planned Stage 4 comparison. Freeze `recommended.json` after Stage 2 and before the confirmation run.

For a fit initialized from a parent, match its objective to the new head. For example, use an MSE parent for `R3_objective/mse_baseline.json` and hold the training labels constant across the comparison. Check `fresh_frac` in each configuration for its held-out fraction.
