"""Transport-independent paired ES coordinator, with an independent live-log replay.

A single writer calls receive() in queue order. Dispatch ticket(i) to a worker
and evaluate the two weights on the same task and random tape. A deadline fixes
a *pair* prefix. Do not send an incomplete score into the optimizer.
"""
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt, ulp
from random import Random

from estimators import ht


CANCELLATION_RATIO = sqrt(ulp(1.))


def finite(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def checked_credit(exact):
    """A true zero is legal. Losing a nonzero credit is a failed receipt."""
    try:
        value = float(exact)
    except OverflowError as error:
        raise ValueError('unrepresentable weighted contribution') from error
    if value == 0 and exact:
        raise ValueError('weighted contribution underflows to zero')
    return value


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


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
        if not finite(sigma) or sigma <= 0 or not finite(2*sigma) or not all(map(finite, self.w)):
            raise ValueError('invalid weights or perturbation scale')
        if any(len(z) != len(self.w) or not all(map(finite, z)) for z in self.z):
            raise ValueError('invalid direction dimensions or values')
        if len(self.probs) != self.n or any(not finite(p) or not 0 < p <= 1 for p in self.probs):
            raise ValueError('one positive probability per pair required')
        if split and any(p != 1 for p in self.probs):
            raise ValueError('split credit requires all results')
        if type(version) not in (int, str) or type(seed) not in (int, str):
            raise ValueError('use an integer or text version and seed')
        if type(split) is not bool:
            raise ValueError('split must be a Boolean')
        self._receipts = {}
        self._design = {}
        self._emitted = {}

    def ticket(self, i):
        if type(i) is not int or not 0 <= i < self.n:
            raise IndexError(i)
        plus = tuple(x+self.sigma*y for x,y in zip(self.w,self.z[i]))
        minus = tuple(x-self.sigma*y for x,y in zip(self.w,self.z[i]))
        if not all(map(finite, plus + minus)):
            raise ValueError('unrepresentable ticket weights')
        return dict(version=self.version, pair=i, plus=plus, minus=minus)

    @property
    def design(self):
        """After the cutoff, map pair IDs to (probability, selected)."""
        return self._design.copy()

    @property
    def cancel(self):
        return tuple(i for i,(p,take) in self._design.items()
                     if not take and i not in self._receipts)

    @property
    def unsettled(self):
        """Every outstanding receipt, including costs for canceled pairs."""
        return tuple(i for i in range(self.n) if i not in self._receipts)

    def _plan_digest(self):
        if type(self.version) not in (str, int):
            raise ValueError('checkpoint versions must be integers or strings')
        return sha256(encode([self.version, self.w, self.z, self.sigma, self.k,
                              self.probs, self.seed, self.split])).hexdigest()

    def checkpoint(self):
        """Private JSON bytes. Record their SHA-256 separately before applying updates."""
        return encode({
            'schema': 'late-credit-v1',
            'plan_sha256': self._plan_digest(),
            'receipts': [[i, scores, *cost] for i, (scores, cost) in self._receipts.items()],
            'design': [[i, p, kept] for i, (p, kept) in self._design.items()],
            'credits_sha256': sha256(encode(self._emitted)).hexdigest(),
        })

    @classmethod
    def restore(cls, data, expected_sha256, **plan):
        """Replay onto the original plan. Reconcile returned credits by version and part."""
        if type(data) is not bytes or sha256(data).hexdigest() != expected_sha256:
            raise ValueError('checkpoint bytes differ from the saved SHA-256')
        fresh = cls(**plan)
        try:
            record = json.loads(data)
            if record['schema'] != 'late-credit-v1' or record['plan_sha256'] != fresh._plan_digest():
                raise ValueError('checkpoint format or dispatch plan differs')
            if not isinstance(record['receipts'], list) or len(record['receipts']) > fresh.n:
                raise ValueError('invalid receipt list')
            credits = []
            for i, scores, worker, accelerator, cpu in record['receipts']:
                credits.extend(fresh.receive(fresh.version, i, scores, worker_seconds=worker,
                                             accelerator_seconds=accelerator, cpu_seconds=cpu))
            # Compare regenerated selection, receipts, and credits. Noncanonical
            # records (including hidden scores on excluded pairs) must fail.
            if fresh.checkpoint() != data:
                raise ValueError('recorded design or credits differ from replay')
        except (TypeError, KeyError, IndexError, RecursionError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError('invalid checkpoint format') from error
        return fresh, credits

    def _contribution(self, i, scores, probability):
        # Fraction(float) preserves the received binary value. Form each
        # weighted coordinate before rounding, even for mixed int/float scores.
        plus, minus = scores
        factor = (Fraction(plus) - Fraction(minus)) / (2 * Fraction(self.sigma))
        vector = [factor * Fraction(x) for x in self.z[i]]
        probability = Fraction(probability)
        for coordinate in vector:
            checked_credit(coordinate / probability)
        return vector, probability

    def receive(self, version, i, scores, *, worker_seconds, accelerator_seconds,
                cpu_seconds=0.):
        """Supply (plus, minus) or None for an excluded job. Return ready credits.

        A missing selected outcome raises. Retry the same ticket without redrawing
        a coin. Include the summed cost of all attempts on the final receipt.
        Keep the version and part as an idempotency key at the optimizer.
        """
        if (type(version) is not type(self.version) or version != self.version
                or type(i) is not int or not 0 <= i < self.n):
            raise ValueError('wrong version or ID')
        if i in self._receipts:
            raise ValueError('duplicate receipt')
        cost = (worker_seconds, accelerator_seconds, cpu_seconds)
        if any(not finite(x) or x < 0 for x in cost):
            raise ValueError('resource charges must be nonnegative finite JSON numbers')
        probability, selected = self._design.get(i, (1., True))
        if selected:
            if isinstance(scores, (dict, set, frozenset, str, bytes, bytearray, memoryview)):
                raise ValueError('use an ordered plus/minus pair')
            try:
                plus, minus = scores
            except (ValueError, TypeError):
                raise ValueError('both finite sign scores are required') from None
            if not finite(plus) or not finite(minus):
                raise ValueError('both finite sign scores are required')
            scores = (plus, minus)
            self._contribution(i, scores, probability)
        else:
            # Never inspect or retain the reward of an excluded pair.
            scores = None
        receipts = {**self._receipts, i: (scores, cost)}
        design = self._design
        if len(receipts) == self.k:
            rng = Random(self.seed)
            design = {j: (1., True) for j in receipts}
            for j, p in enumerate(self.probs):
                if j not in receipts:
                    design[j] = (p, rng.random() < p)
        try:
            totals = tuple(fsum(column) for column in zip(*(c for _, c in receipts.values())))
            updates = self._ready(receipts, design)
        except OverflowError as error:
            raise ValueError('unrepresentable total cost or credit') from error
        # A bad receipt must not consume a ticket, toss a lasting coin or
        # mark a part emitted. Commit only after the whole event succeeds.
        self._receipts, self._design, self._totals = receipts, design, totals
        for update in updates:
            self._emitted[update['part']] = tuple(update['g'])
        return updates

    def _ready(self, receipts, design):
        chosen = [j for j, (p, keep) in design.items() if keep]
        groups = [('all', chosen)]
        if self.split:
            groups = [('early', chosen[:self.k]), ('late', chosen[self.k:])]
        out = []
        for name, ids in groups:
            if not ids or name in self._emitted or not all(j in receipts for j in ids):
                continue
            observations = [self._contribution(j, receipts[j][0], design[j][0]) for j in ids]
            gradient = ht(observations, self.n)
            # Keep the original fsum path for well-conditioned updates.
            # A mean tiny relative to the largest weighted term can lose
            # half the available digits, including its sign. Sum exactly.
            for axis, value in enumerate(gradient):
                terms = [v[axis] / p for v, p in observations]
                peak = max(abs(float(t)) for t in terms)
                if abs(value) <= peak * CANCELLATION_RATIO:
                    gradient[axis] = checked_credit(sum(terms) / self.n)
            out.append(dict(version=self.version, part=name, ids=ids, g=gradient))
        return out

    def close(self):
        if len(self._receipts) != self.n:
            raise RuntimeError('unsettled jobs, including canceled jobs')
        worker, accelerator, cpu = self._totals
        return dict(version=self.version, design=self.design, order=list(self._receipts),
                    receipts=self._receipts.copy(), worker_seconds=worker,
                    accelerator_hours=accelerator/3600, cpu_seconds=cpu)
