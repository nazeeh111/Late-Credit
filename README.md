# Late Credit
[Restart a cohort](RECOVERY.md) · [Run the two-pair example](resume.py) · [Check recovery on the frozen data](test_recovery.py)

A paired evolution strategies trainer that accounts for expensive successes. At the same weights, an early contribution of −1 and a late contribution of +3 have mean +1. Acting on just the first pair steps in the opposite direction.

Run `python3 check.py` with CPython 3.12 and the standard library. It reconstructs 1,152 verified pairs from [numeric traces](results/frozen.csv), checks all three delay orders against the recorded replay digest and enumerates all 64 tail masks for each of three follow-up rules. The exact example and its 50,000 seeded draws per probability are in [the gate](results/gate.json).

The [portable coordinator](scheduler.py) accepts whole pairs, records inclusion probabilities and requires a cost receipt even for canceled jobs. The [CPU trainer](train.py) compares eight scheduling and objective controls. See the [design](protocol.md). To run fresh measurements use a separate working copy and run `replay.py`, `train.py`, `audit.py`, `analyze.py`, then `diagnostics.py` in that order.

The implementation adapts seeded evaluation from [Qiu et al.](https://proceedings.mlr.press/v306/qiu26f.html) and [es-at-scale](https://github.com/VsonicV/es-at-scale), with raw paired differences. It examines [bounded lag](https://arxiv.org/abs/2610.04196) and [evaluation-time bias](https://arxiv.org/abs/2303.15543) on generated CPU tasks. Its expectation and variance formulas concern a single frozen update.
