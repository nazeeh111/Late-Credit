"""Pre-training gate and exact enumeration on real frozen pairs, no mutations."""
import gzip
import json
from itertools import product
from math import prod, fsum, isclose
from fractions import Fraction as F
from pathlib import Path

from allocation import allocate, envelope, risk
from estimators import gate, mean_vector, dot, ht
from ranks import example
from replay import TRACE, replay
from tasks import N, K, gradient, problem, spec, verify


def enumerate_mask(gs, probs, k=K):
    """Exact design sum up to vector floating point arithmetic."""
    n = len(gs)
    full = mean_vector(gs)
    assert len(probs) == n-k
    terms = []
    for bits in product([0, 1], repeat=n-k):
        weight = prod(p if bit else 1-p for p, bit in zip(probs, bits))
        if weight:
            g = ht([(v, 1.) for v in gs[:k]] +
                   [(v, p) for v, p, keep in zip(gs[k:], probs, bits) if keep], n)
            terms.append((weight, g))
    assert fsum(w for w, g in terms) == 1
    avg = [fsum(w * g[j] for w, g in terms) for j in range(len(full))]
    err = max(abs(a-b) for a, b in zip(avg, full))
    mse = fsum(w * fsum((a-b)**2 for a, b in zip(g, full)) for w, g in terms)
    assert err < 1e-12 and isclose(mse, risk(gs[k:], probs, n), abs_tol=1e-12)
    return dict(mse=mse, max_error=err, opposite=fsum(
        w for w, g in terms if dot(full, g) < 0))


def check():
    if not __debug__:
        raise RuntimeError('run without -O so all integrity checks are active')
    receipt = gate()
    assert receipt == json.loads(Path('results/gate.json').read_text())
    assert example() == dict(naive=[F(1,2), F(7,6)], comparison=[F(1,6), F(7,6)])
    with gzip.open(TRACE, 'rt') as f:
        cs = json.load(f)
    assert len(cs) == 96
    for j, rows in enumerate(cs):
        assert len(rows) == N and len({tuple(r['w']) for r in rows}) == 1
        for i, r in enumerate(rows):
            assert spec(1000+j, i) == (r['key'], r['z'])
            assert len(r['answers']) == 2
            assert all(not a or verify(problem(r['key']), a) for a in r['answers'])
    saved = json.loads(Path('results/replay.json').read_text())
    assert saved['records'] == replay(cs)
    checks = []
    for rec in saved['records']:
        j = rec['cohort']
        rows = [cs[j][i] for i in rec['order']]
        gs = list(map(gradient, rows))
        ub = [envelope(1000+j, r['i'], r['w']) for r in rows[K:]]
        assert all(dot(v, v) <= b+1e-12 for v, b in zip(gs[K:], ub))
        fair = enumerate_mask(gs, [0.5] * (N-K))
        assert isclose(fair['mse'], rec['expected_ht_mse'], abs_tol=1e-12)
        priority = enumerate_mask(gs, allocate(ub))
        cert = enumerate_mask(gs, allocate(ub, exact=True))
        assert cert['mse'] < 1e-24 and priority['mse'] <= fair['mse'] + 1e-12
        checks.append(dict(law=rec['law'], cohort=j, fair=fair, allocated=priority,
                           certified=cert))
    assert len(checks) == 288
    return dict(example=receipt, designs=checks,
                max_error=max(row[k]['max_error'] for row in checks
                              for k in ('fair', 'allocated', 'certified')))


if __name__ == '__main__':
    result = check()
    print(json.dumps(dict(example=result['example'], complete_replays=len(result['designs']),
                          max_coordinate_error=result['max_error']), indent=2))
