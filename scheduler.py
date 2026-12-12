"""Transport-independent paired ES coordinator, with an independent live-log replay.

A single writer calls receive() in queue order. Dispatch ticket(i) to a worker
and evaluate the two weights on the same task and random tape. A deadline fixes
a *pair* prefix. Do not send an incomplete score into the optimizer.
"""
from math import fsum, isfinite
from random import Random

from estimators import ht


class Cohort:
    """Fixed-source cohort. Put this object behind a serialized receipt queue.

    Probabilities may vary by ID and must be fixed without observing any tail
    scores. Set split=True for a two-part, full-completion ledger. Use a fresh
    independent design seed per cohort. Each ID must send a final receipt even
    after cooperative cancellation. Accounting stays open until every ID settles.
    """
    def __init__(self, version, weights, directions, sigma, prefix, probabilities, seed,
                 *, split=False):
        self.version = version
        self.w = tuple(weights)
        self.z = tuple(tuple(g) for g in directions)
        self.n = len(self.z)
        self.probs = tuple(probabilities)
        self.sigma, self.k, self.seed, self.split = sigma, prefix, seed, split
        if not self.w or not self.n or type(prefix) is not int or not 1 <= prefix <= self.n:
            raise ValueError('require a nonempty cohort and 1 <= prefix <= N')
        if not isfinite(sigma) or sigma <= 0 or not all(map(isfinite,self.w)):
            raise ValueError('invalid weights or perturbation scale')
        if any(len(z) != len(self.w) or not all(map(isfinite,z)) for z in self.z):
            raise ValueError('invalid direction dimensions or values')
        if len(self.probs) != self.n or any(not 0 < p <= 1 for p in self.probs):
            raise ValueError('one positive probability per pair required')
        if split and any(p != 1 for p in self.probs):
            raise ValueError('split credit requires all results')
        if not isinstance(seed,(int,str)):
            raise ValueError('use a reproducible integer or text seed')
        self._receipts = {}
        self._design = {}
        self._emitted = set()

    def ticket(self, i):
        if type(i) is not int or not 0 <= i < self.n:
            raise IndexError(i)
        return dict(version=self.version, pair=i, plus=tuple(
                    x+self.sigma*y for x,y in zip(self.w,self.z[i])),
                    minus=tuple(x-self.sigma*y for x,y in zip(self.w,self.z[i])))

    @property
    def design(self):
        """After the cutoff, map pair IDs to (probability, selected)."""
        return self._design.copy()

    @property
    def cancel(self):
        return tuple(i for i,(p,take) in self._design.items()
                     if not take and i not in self._receipts)

    def receive(self, version, i, scores, *, worker_seconds, accelerator_seconds,
                cpu_seconds=0.):
        """Supply (plus, minus) or None for an excluded job. Return ready credits.

        A missing selected outcome raises; retry the same ticket, never redraw
        a coin. Include the summed cost of all attempts on the final receipt.
        Keep the version and part as an idempotency key at the optimizer.
        """
        if version != self.version or type(i) is not int or not 0 <= i < self.n:
            raise ValueError('wrong version or ID')
        if i in self._receipts:
            raise ValueError('duplicate receipt')
        cost = (worker_seconds, accelerator_seconds, cpu_seconds)
        if any(not isfinite(x) or x < 0 for x in cost):
            raise ValueError('invalid resource charge')
        selected = self._design.get(i, (1., True))[1]
        if selected:
            if scores is None or len(scores) != 2 or not all(map(isfinite,scores)):
                raise ValueError('both finite sign scores are required')
            scores = tuple(scores)
        else:
            # Never inspect or retain the reward of an excluded pair.
            scores = None
        self._receipts[i] = (scores,cost)
        if len(self._receipts) == self.k:
            rng = Random(self.seed)
            self._design = {j: (1., True) for j in self._receipts}
            for j,p in enumerate(self.probs):
                if j not in self._receipts:
                    self._design[j] = (p, rng.random() < p)
        if not self._design:
            return []
        chosen = [j for j,(p,keep) in self._design.items() if keep]
        groups = [('all', chosen)]
        if self.split:
            groups = [('early', chosen[:self.k]), ('late', chosen[self.k:])]
        out = []
        for name,ids in groups:
            if not ids or name in self._emitted or not all(j in self._receipts for j in ids):
                continue
            observations = []
            for j in ids:
                (a,b),_ = self._receipts[j]
                observations.append(([(a-b)*x/(2*self.sigma) for x in self.z[j]],
                                     self._design[j][0]))
            out.append(dict(version=version, part=name, ids=ids, g=ht(observations,self.n)))
            self._emitted.add(name)
        return out

    def close(self):
        if len(self._receipts) != self.n:
            raise RuntimeError('unsettled jobs, including canceled jobs')
        return dict(version=self.version, design=self.design, order=list(self._receipts),
                    receipts=self._receipts.copy(),
                    worker_seconds=fsum(c[0] for _,c in self._receipts.values()),
                    accelerator_hours=fsum(c[1] for _,c in self._receipts.values())/3600,
                    cpu_seconds=fsum(c[2] for _,c in self._receipts.values()))
