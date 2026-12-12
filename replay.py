"""Collect immutable traces and resample only inclusion and arrival order."""
import gzip, json
from random import Random
from statistics import fmean
from pathlib import Path
from time import perf_counter, process_time
from estimators import gate, mean_vector, cosine, ht, sample_tail, dot
from tasks import N, K, INITIAL, evaluate, gradient

ROOT = Path('results')
TRACE = ROOT/'frozen.json.gz'

def ranks(rows):
    rewards = [int(bool(ans)) for r in rows for ans in r['answers']]
    if not rewards:
        raise ValueError
    # midrank divided by population size minus one, before differencing
    u = [(sum(v<y for v in rewards)+.5*(rewards.count(y)-1))/(len(rewards)-1)
         for y in rewards]
    return [[(u[2*i]-u[2*i+1])*z for z in r['z']] for i,r in enumerate(rows)]

def collect():
    cohorts = []
    for j in range(96):
        w = [INITIAL,[-.2,.35,.35,0,.1,0,0],[0,.9,.9,0,.3,0,0]][j%3]
        cohorts.append([evaluate(1000+j,i,w) for i in range(N)])
    with gzip.open(TRACE.with_suffix('.tmp'),'wt') as f:
        json.dump(cohorts,f)
    TRACE.with_suffix('.tmp').replace(TRACE)

def replay(cohorts):
    records = []
    for name in ('shuffled','natural','outcome'):
        for j,rows in enumerate(cohorts):
            rng = Random(f'{name}/{j}')
            delays = [r['seconds'] for r in rows]
            if name=='shuffled':
                rng.shuffle(delays)
            if name=='outcome':
                # Stress: a successful long certificate adds twice the maximum time.
                delays = [t+2*max(delays)*any(len(a)>1 for a in r['answers'])
                          for t,r in zip(delays,rows)]
            order = sorted(range(N),key=delays.__getitem__)
            gs = list(map(gradient,rows))
            full = mean_vector(gs)
            first = mean_vector(gs[i] for i in order[:K])
            tail = order[K:]
            exact = sum(dot(gs[i],gs[i]) for i in tail)/N**2
            def err(x):
                return sum((a-b)**2 for a,b in zip(x,full))
            def measures(x):
                c = cosine(x,full)
                return [err(x),int(c is not None and c<0),int(not dot(x,x))]
            sims = []
            for rep in range(128):
                d = sample_tail(order,K,.5,rng)
                h = ht([(gs[i],p) for i,(p,take) in d.items() if take],N)
                thin = mean_vector(rng.sample(gs,K))
                sims.append((h,measures(h),measures(thin)))
            records.append(dict(law=name,cohort=j,order=order,source=full,
                first=measures(first),expected_ht_mse=exact,
                ht=mean_vector(x[1] for x in sims),random=mean_vector(x[2] for x in sims),
                ht_mean=mean_vector(x[0] for x in sims)))
    return records

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    checks=gate()
    (ROOT/'gate.json').write_text(json.dumps(checks,indent=2)+'\n')
    if not TRACE.exists():
        collect()
    with gzip.open(TRACE,'rt') as f:
        cohorts=json.load(f)
    assert len(cohorts)==96 and all(len(c)==N for c in cohorts)
    records=replay(cohorts)
    out=dict(records=records,job_cpu=sum(r['cpu'] for c in cohorts for r in c))
    (ROOT/'replay.json').write_text(json.dumps(out,indent=1))
    for law in ('shuffled','natural','outcome'):
        rs=[r for r in records if r['law']==law]
        print(law, {m:mean_vector(r[m] for r in rs) for m in ('first','ht','random')},
              'exact',fmean(r['expected_ht_mse'] for r in rs))
