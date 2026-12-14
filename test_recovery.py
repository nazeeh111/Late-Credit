"""Recovery at dispatch, cutoff and settlement using only archived or simulated receipts."""
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum
import unittest

from check import frozen
from resume import example
from scheduler import Cohort
from tasks import SIGMA, K


def recover(data, plan):
    return Cohort.restore(data, sha256(data).hexdigest(), **plan)


class Recovery(unittest.TestCase):
    plan = dict(version=1, weights=[0.], directions=[[1.], [1.]], sigma=.5,
                prefix=1, probabilities=[1., .5], seed=0)
    fee = dict(worker_seconds=1., accelerator_seconds=0.)

    def test_all_frozen_cut_points(self):
        for version, rows in enumerate(frozen()):
            n = len(rows)
            ordered = sorted(rows, key=lambda r: r['seconds'])
            for split in (False, True):
                plan = dict(version=version, weights=rows[0]['w'], directions=[r['z'] for r in rows],
                            sigma=SIGMA, prefix=K, probabilities=[1. if split else .5]*n,
                            seed=f'restart/{version}', split=split)
                direct, restarted = Cohort(**plan), Cohort(**plan)
                credits = []
                for row in [*ordered, None]:
                    restarted, replayed = recover(restarted.checkpoint(), plan)
                    self.assertEqual(replayed, credits)
                    self.assertEqual(restarted.unsettled, direct.unsettled)
                    self.assertEqual(restarted.cancel, direct.cancel)
                    self.assertEqual(restarted.design, direct.design)
                    if row is None:
                        break
                    i = row['i']
                    # A late unselected score must not be accessed, even on a retry.
                    scores = object() if i in direct.cancel else tuple(int(bool(a)) for a in row['answers'])
                    fees = dict(worker_seconds=row['seconds'], cpu_seconds=row['cpu'], accelerator_seconds=0.)
                    emitted = direct.receive(version, i, scores, **fees)
                    self.assertEqual(restarted.receive(version, i, scores, **fees), emitted)
                    credits.extend(emitted)
                self.assertEqual(restarted.close(), direct.close())
                self.assertEqual(restarted.close()['worker_seconds'], fsum(r['seconds'] for r in rows))
                # Independent whole-pair estimator with the original population denominator.
                chosen = [(rows[i], p) for i, (p, keep) in direct.design.items() if keep]
                for j in range(len(plan['weights'])):
                    total = fsum((bool(r['answers'][0])-bool(r['answers'][1]))*r['z'][j]/p
                                 for r, p in chosen) / (2*SIGMA*n)
                    self.assertAlmostEqual(total, sum(c['g'][j] for c in credits), places=12)

    def test_dispatch_identity_and_ignored_rewards(self):
        q = Cohort(**self.plan)
        event = q.receive(1, 0, (0, 1), **self.fee)[0]
        event['g'][0] = 12
        self.assertEqual(q.cancel, (1,))
        q.receive(1, 1, object(), **self.fee)
        data = q.checkpoint()
        self.assertIsNone(json.loads(data)['receipts'][1][1])
        self.assertNotIn(b'seed', data)
        self.assertEqual(recover(data, self.plan)[1][0]['g'], [-.5])
        for change in (dict(seed=1), dict(version=2), dict(prefix=2), dict(weights=[.1]),
                       dict(probabilities=[1., .7]), dict(directions=[[-1.], [1.]])):
            with self.assertRaisesRegex(ValueError, 'plan'):
                recover(data, {**self.plan, **change})
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            Cohort.restore(data+b' ', sha256(data).hexdigest(), **self.plan)
        for change in ('selection', 'scores', 'credit', 'duplicate', 'missing'):
            record = json.loads(data)
            if change == 'selection':
                record['design'][1][2] = True
            elif change == 'scores':
                record['receipts'][1][1] = [0, 1]
            elif change == 'credit':
                record['credits_sha256'] = '0'*64
            elif change == 'duplicate':
                record['receipts'][1] = record['receipts'][0]
            else:
                record['receipts'][0][1] = None
            revised = json.dumps(record, separators=(',', ':'), sort_keys=True).encode()
            with self.subTest(change=change), self.assertRaises(ValueError):
                recover(revised, self.plan)
        self.assertEqual(q.checkpoint(), data)

    def test_refusal_keeps_ticket_open(self):
        plan = {**self.plan, 'seed': 1}
        q = Cohort(**plan)
        before = q.checkpoint()
        for version, scores in [(True, (1., 0.)), (1, (1e308, -1e308)), (1, (0.,)), (1, object()), (1, {0, 1})]:
            with self.assertRaises(ValueError):
                q.receive(version, 0, scores, **self.fee)
            self.assertEqual(q.checkpoint(), before)
        q.receive(1, 0, (0, 1), worker_seconds=1e308, accelerator_seconds=0.)
        cutoff = q.checkpoint()
        for scores, cost in [(None, 2.), ((3, 0), 1e308), ((1e308, 0), 2.)]:
            with self.assertRaises(ValueError):
                q.receive(1, 1, scores, worker_seconds=cost, accelerator_seconds=0.)
            self.assertEqual(q.checkpoint(), cutoff)
        restored, credits = recover(cutoff, plan)
        self.assertFalse(credits)
        self.assertEqual(restored.receive(1, 1, (3, 0), **self.fee)[0]['g'], [2.5])
        with self.assertRaises(ValueError):
            restored.receive(1, 1, (3, 0), **self.fee)
        self.assertEqual(restored.close()['order'], [0, 1])

    def test_exact_difference_and_scaled_product_survive_restore(self):
        for plus, minus, direction, sigma in [
            (9007199254740993, 9007199254740992., 1., .5),
            (9007199254740992., 9007199254740993, 1., .5),
            (1e-300, 0, 1e-100, 1e-200),
            (1e308, -1e308, 1e-308, .5),
        ]:
            plan = {**self.plan, 'directions': [[direction]], 'sigma': sigma, 'probabilities': [1.]}
            cohort = Cohort(**plan)
            expected = float((Fraction(plus) - Fraction(minus)) * Fraction(direction)
                             / (2 * Fraction(sigma)))
            self.assertNotEqual(expected, 0.)
            updates = cohort.receive(1, 0, (plus, minus), **self.fee)
            self.assertEqual(updates[0]['g'], [expected])
            restored, replayed = recover(cohort.checkpoint(), plan)
            self.assertEqual(replayed, updates)
            self.assertEqual(restored.unsettled, ())

    def test_loss_of_nonzero_credit_is_atomic(self):
        plan = {**self.plan, 'directions': [[1e-100], [1.]]}
        cohort = Cohort(**plan)
        before = cohort.checkpoint()
        with self.assertRaises(ValueError):
            cohort.receive(1, 0, (1e-300, 0.), **self.fee)
        self.assertEqual(cohort.checkpoint(), before)
        self.assertEqual(cohort.design, {})
        cohort.receive(1, 0, (1., 0.), **self.fee)

        # A representable pair can still disappear on division by N.
        plan = {**self.plan, 'prefix': 2}
        cohort = Cohort(**plan)
        cohort.receive(1, 0, (0, 0), **self.fee)
        before = cohort.checkpoint()
        with self.assertRaises(ValueError):
            cohort.receive(1, 1, (5e-324, 0.), **self.fee)
        self.assertEqual(cohort.checkpoint(), before)
        self.assertEqual(cohort.receive(1, 1, (1., 0.), **self.fee)[0]['g'], [.5])

    def test_cancellation_of_individually_rounded_terms(self):
        plan = {**self.plan, 'prefix': 2}
        cohort = Cohort(**plan)
        self.assertFalse(cohort.receive(1, 0, (2**53 + 1, 0), **self.fee))
        updates = cohort.receive(1, 1, (0, 2**53), **self.fee)
        self.assertEqual(updates[0]['g'], [.5])
        self.assertEqual(recover(cohort.checkpoint(), plan)[1], updates)

        plan.update(prefix=3, directions=[[1.]] * 3, probabilities=[1.] * 3)
        for scores in ((2**53 + 1, -2**53, -1), (2**53 + 3, -2**53, -2)):
            cohort = Cohort(**plan)
            for i, score in enumerate(scores):
                updates = cohort.receive(1, i, (score, 0), **self.fee)
            self.assertEqual(updates[0]['g'], [sum(scores) / 3])
            self.assertEqual(recover(cohort.checkpoint(), plan)[1], updates)

    def test_only_json_numbers_on_receipts(self):
        class Unreadable:
            def __iter__(self):
                raise AssertionError('inspected canceled reward')

        for invalid in (False, True, Fraction(1, 2)):
            cohort = Cohort(**self.plan)
            initial = cohort.checkpoint()
            for field in ('worker_seconds', 'accelerator_seconds', 'cpu_seconds'):
                with self.assertRaises(ValueError):
                    cohort.receive(1, 0, (1, 0), **{**self.fee, field: invalid})
                self.assertEqual(cohort.checkpoint(), initial)
            for scores in ((1, invalid), (invalid, 0)):
                with self.assertRaises(ValueError):
                    cohort.receive(1, 0, scores, **self.fee)
                self.assertEqual(cohort.checkpoint(), initial)
            updates = cohort.receive(1, 0, (1, 0), **self.fee)
            self.assertEqual(cohort.cancel, (1,))
            before = cohort.checkpoint()
            with self.assertRaises(ValueError):
                cohort.receive(1, 1, Unreadable(), worker_seconds=invalid, accelerator_seconds=0)
            self.assertEqual(cohort.checkpoint(), before)
            self.assertFalse(cohort.receive(1, 1, Unreadable(), **self.fee))
            restored, replayed = recover(cohort.checkpoint(), self.plan)
            self.assertEqual(replayed, updates)
            self.assertEqual(restored.close()['worker_seconds'], 2.)

    def test_demo(self):
        self.assertEqual(example(1, split=True)['total'], 1)
        self.assertEqual(example(1, split=True)['replayed_parts'], ['early'])
        self.assertEqual(example(1)['total'], 2.5)
        self.assertEqual(example(0)['total'], -.5)
        self.assertEqual(example(0)['worker_seconds'], 2)
