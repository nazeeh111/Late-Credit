"""Frozen finite population estimators. Each row represents both signs."""
from fractions import Fraction as F
from math import fsum, sqrt
from random import Random
from statistics import fmean, pvariance

def mean_vector(vs):
    vs = list(vs)
    if not vs:
        raise ValueError("empty cohort")
    return [fmean(col) for col in zip(*vs, strict=True)]

def dot(a, b):
    return fsum(x*y for x,y in zip(a,b,strict=True))

def cosine(a,b):
    den = sqrt(dot(a,a)*dot(b,b))
    return dot(a,b)/den if den else None

def sample_tail(order, k, p, rng):
    """Freeze the risk set before tossing fresh coins. No replacement of failures."""
    if not 0 < p <= 1 or len(set(order)) != len(order) or not 0 <= k <= len(order):
        raise ValueError("invalid inclusion design")
    return {i: (1., True) if j < k else (p, rng.random() < p)
            for j,i in enumerate(order)}

def ht(rows, n):
    # rows contain only observed pairs. Never normalize by the realized weight.
    rows = list(rows)
    if not 0 < len(rows) <= n or any(not 0 < p <= 1 for v,p in rows):
        raise ValueError("invalid cohort or probability")
    return [fsum(x/p for x,(_,p) in zip(col,rows))/n
            for col in zip(*(v for v,p in rows), strict=True)]

def gate():
    # z = 1, sigma = 1/2. One unit of each type in every cohort.
    scores = [(0,1,1),(3,0,3)]
    x = [F(a-b) for a,b,t in scores]
    early = [i for i,(_,_,t) in enumerate(scores) if t <= 2]
    full, first = sum(x)/2, sum(x[i] for i in early)/len(early)
    assert (full,first) == (1,-1)
    out = []
    for p in (F(1,4),F(1,2),F(1)):
        support = [(x[0]/2,1-p), ((x[0]+x[1]/p)/2,p)]
        mu = sum(v*w for v,w in support)
        var = sum((v-mu)**2*w for v,w in support)
        assert mu == full and var == F(9,4)*(1/p-1)
        rng = Random(842)
        draws = []
        for _ in range(50000):
            order = sorted(range(2),key=lambda i:scores[i][2])
            design = sample_tail(order,1,float(p),rng)
            vals = [scores[i][0]-scores[i][1] for i in order]
            assert fmean(vals)==full and vals[order[0]]==first
            draws.append(ht([([vals[i]],q) for i,(q,take) in design.items() if take],2)[0])
        assert abs(fmean(draws)-mu)<.045 and abs(pvariance(draws)-var)<.15
        out.append(dict(p=str(p),full=str(full),first=str(first),mean=str(mu),
                        variance=str(var),seed=842,reps=len(draws),
                        empirical=fmean(draws),empirical_var=pvariance(draws)))
    return out

if __name__ == '__main__':
    import json
    print(json.dumps(gate(),indent=2))
