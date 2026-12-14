"""Replay a simulated cutoff and restart. No training, worker pool or storage required."""
import argparse
from hashlib import sha256
import json

from scheduler import Cohort


def example(seed, *, split=False):
    plan = dict(version=7, weights=[0.], directions=[[1.], [1.]], sigma=.5, prefix=1,
                probabilities=[1., 1. if split else .5], seed=seed, split=split)
    cohort = Cohort(**plan)
    early = cohort.receive(7, 0, (0, 1), worker_seconds=1., accelerator_seconds=0.)
    data = cohort.checkpoint()
    digest = sha256(data).hexdigest()
    # In memory for this demonstration. A real optimizer must atomically
    # commit the credit and its unique key in durable storage.
    applied = {}

    def apply(credits):
        for event in credits:
            key = (event['version'], event['part'])
            amount = event['g'][0]
            if applied.setdefault(key, amount) != amount:
                raise ValueError('an existing credit changed')

    apply(early)
    recovered, replayed = Cohort.restore(data, digest, **plan)
    apply(replayed)
    canceled = 1 in recovered.cancel
    apply(recovered.receive(7, 1, None if canceled else (3, 0),
                            worker_seconds=1. if canceled else 3., accelerator_seconds=0.))
    bill = recovered.close()
    return dict(tail='canceled' if canceled else 'selected',
                replayed_parts=[event['part'] for event in replayed],
                credits={part: value for (_, part), value in applied.items()},
                total=sum(applied.values()), worker_seconds=bill['worker_seconds'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(dict(simulated=True, split=example(1, split=True),
                          sampled=example(1), canceled=example(0)), indent=2))
