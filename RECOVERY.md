# Restart a cohort

A queue reader stops just after the cutoff. Has the optimizer already applied the early update? Which pairs should finish? Which still owe a cost receipt? Replay the coordinator on the original dispatch plan and reconcile each returned credit before taking more receipts.

## Try three interruptions

From the checkout root, use CPython 3.12 with its standard library.

```sh
python3 resume.py
python3 -m unittest -v test_recovery
python3 check.py
```

The [demo](resume.py) uses the same two pair contributions as the [frozen example](results/gate.json), −1 and +3. The first pair always completes. In the split ledger, the early credit has already reached the simulated optimizer when the coordinator stops.

| Simulated run | Already applied at crash | Returned by restore | Credited on final receipt | Total | Worker seconds |
|---|---:|---:|---:|---:|---:|
| Split, keep both pairs | −0.5 | −0.5 | +1.5 | +1 | 4 |
| Sample, late pair selected | 0 | none | +2.5 | +2.5 | 4 |
| Sample, late pair canceled | −0.5 | −0.5 | none | −0.5 | 2 |

The duplicate −0.5 carries the same key, so the demo counts it once. The two sampled outcomes have equal probability under the stated design. Their mean is +1 for this frozen update. The simulated worker costs include the canceled job. They are illustrative numbers.

## Save a receipt before applying credit

```python
from hashlib import sha256
from scheduler import Cohort

plan = dict(version=7, weights=[0.], directions=[[1.], [1.]],
            sigma=.5, prefix=1, probabilities=[1., 1.], seed=1, split=True)
q = Cohort(**plan)
updates = q.receive(7, 0, (0, 1), worker_seconds=1., accelerator_seconds=0.)
data = q.checkpoint()
digest = sha256(data).hexdigest()
# Retain the checkpoint and its trusted digest before applying updates.

resumed, replayed = Cohort.restore(data, digest, **plan)
assert replayed == updates
assert resumed.unsettled == (1,)
late = resumed.receive(7, 1, (3, 0), worker_seconds=3., accelerator_seconds=0.)
assert late[0]["g"] == [1.5]
assert resumed.close()["worker_seconds"] == 4.
```

Use one writer. Persist the new checkpoint and its receipt position before acknowledging the queue item or applying credit. Keep the current digest in a separate trusted record and retain the previous complete generation until the new one commits. If persistence fails, resume from the most recent committed generation and replay unacknowledged receipts in their original order. A SHA-256 comparison checks expected bytes. It cannot establish who wrote them.

**Restoration returns every credit already due.** The coordinator cannot tell which reached an optimizer. Use a unique cohort version within a run and apply each `(run, version, part)` once. Commit the optimizer change and the key together. If a repeated key has a different payload, stop and compare dispatch plans. This follows the [request identifier and atomic update pattern](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). The in-memory dictionary in the example illustrates deduplication only.

## What counts as a valid receipt?

Use ordinary Python `int` or finite `float` values for both sign scores and
all three charges. Charges must be nonnegative. Booleans and objects such
as `Fraction` are outside this [JSON number contract](https://docs.python.org/3.12/library/json.html#json.JSONDecoder).
A canceled pair still owes its charges. Its outcome is never read.

The coordinator forms each weighted term using [exact rational values](https://docs.python.org/3.12/library/fractions.html)
of the received numbers. For example, subtracting `9007199254740992.0`
from `9007199254740993` retains the unit difference. Floats mean their
stored binary values. A prior lossy conversion cannot be reversed.

Ordinary updates still sum the rounded weighted terms with `math.fsum` and
divide by the original population size. To handle [severe cancellation](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf),
this implementation sums a coordinate exactly when its provisional mean
has magnitude at most $2^{-26}$ times the largest weighted magnitude.
That threshold triggers more accurate arithmetic. It never discards a small
update. Exact arithmetic adds CPU work on this small-cohort recovery path.

If a weighted term or final credit would overflow or round from a nonzero
value to zero, the receipt fails with `ValueError`. An invalid receipt leaves
the ticket, cutoff and emitted parts unchanged. Correct the input before
retrying. An older checkpoint whose credit digest disagrees with replay
must be reconciled against its original run before proceeding.

## Resolve an interrupted receipt

- `unsettled` includes canceled IDs until their final costs arrive. `cancel` identifies the subset whose rewards are excluded. A racing excluded result is ignored. An incomplete selected result leaves the ticket open. Retry that ticket using the same task and random tape, with all attempt costs on the final receipt.
- `checkpoint()` produces private, canonical JSON bytes. They contain selected scores, resource charges, arrival order and the cutoff design. Restrict access. The plan, seed and optimizer state remain outside the file. Retain the original task assignment as well as every constructor argument, including exact numeric types. Use integer or string versions and ordinary JSON numbers.
- `restore()` builds a separate coordinator, repeats the original [seeded selection](https://docs.python.org/3.12/library/random.html#notes-on-reproducibility), then compares its design, costs, receipts and emitted credit digest. A different plan, byte mismatch or replay discrepancy raises `ValueError`. Recover the original files and runtime before continuing. Never substitute a new seed.
- This is a small-cohort protocol. Restoring an entire ledger replays the ordered receipts. The [test](test_recovery.py) checks both sampled and split credit at all 13 boundaries for each of 96 released cohorts, including before dispatch and after settlement. It validates the source update against a separate weighted sum. It makes no claims about a live queue or the subsequent parameter trajectory.
