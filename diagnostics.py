"""Review checks. Reuse full source and current snapshots. Pay for new late references."""
from collections import defaultdict
from statistics import fmean
from time import process_time, perf_counter
from hashlib import sha256
import json,gzip
from train import OUT,read,save,METHODS
from audit import AUDITS
from analyze import write,ci,ROOT
from tasks import evaluate,gradient,N,K
from estimators import mean_vector,cosine,dot

def late(path,r):
    dest=ROOT/'late'/path.name
    digest=sha256(path.read_bytes()).hexdigest()
    if not dest.exists():
        t,c=perf_counter(),process_time()
        extra=[]
        for com in r['commits']:
            if com['part']=='late':
                ids=r['steps'][com['step']]['ids']
                extra.extend(evaluate(r['seed'],i,com['before']) for i in ids)
        save(dest,dict(digest=digest,extra=extra,cpu=process_time()-c,wall=perf_counter()-t))
    d=read(dest)
    assert d['digest']==digest
    return d

def avg(x):
    values=[i for i in x if i is not None]
    return fmean(values) if values else None

def replay_match():
    with gzip.open(ROOT/'frozen.json.gz','rt') as f:
        cs=json.load(f)
    # Exact squared error of a fixed-size random sample without replacement.
    out={}
    for n in [K,9]:
        vals=[]
        for rows in cs:
            gs=list(map(gradient,rows))
            mu=mean_vector(gs)
            vals.append((1-n/N)/n*sum(sum((x-y)**2 for x,y in zip(g,mu)) for g in gs)/(N-1))
        out[n]=fmean(vals)
    return out

if __name__=='__main__':
    (ROOT/'late').mkdir(exist_ok=True)
    horizon=json.loads((ROOT/'summary.json').read_text())['horizon']
    curves,launch,parts,fees=[],[],[],[]
    extra=[]
    for path in sorted(OUT.glob('*.json.gz')):
        r=read(path)
        a=read(AUDITS/path.name)
        seed,m=r['seed'],r['method']
        commits=r['commits']
        rows={j['i']:j for j in r['jobs']}
        for ch,p in zip(r['checks'],a['scores']):
            idx=ch['step']
            t=0 if idx==0 else commits[idx*(2 if m=='ledger' else 1)-1]['t']
            assert t<=ch['t'] and (idx==0 or commits[idx*(2 if m=='ledger' else 1)-1]['after']==ch['w'])
            curves.append(dict(method=m,seed=seed,step=idx,t=t,logged=ch['t'],success=len(p['ok'])/128))
        if m=='bounded':
            for v in range(len(r['steps'])):
                group=[j for j in rows.values() if j['version']==v]
                assert len({tuple(j['w']) for j in group})==1
                full=mean_vector(map(gradient,group))
                used=[j for j in group if j['used']]
                c=cosine(full,mean_vector(map(gradient,used))) if used else None
                launch.append(dict(seed=seed,version=v,n=len(group),used=len(used),cos=c))
        if m=='ledger':
            d=late(path,r)
            fees.append([d['cpu'],d['wall'],len(d['extra'])])
            refs={(j['i'],tuple(j['w'])):j for j in [*rows.values(),*a['extra'],*d['extra']]}
            for com in commits:
                s=r['steps'][com['step']]
                target=mean_vector(gradient(refs[i,tuple(com['before'])]) for i in s['ids'])
                sixth=sorted(rows[i]['received'] for i in s['ids'])[K-1]
                parts.append(dict(seed=seed,step=com['step'],part=com['part'],sixth=sixth,
                                  commit=com['t'],age=rows[com['ids'][0]]['commit']-rows[com['ids'][0]]['version'],
                                  cos=cosine(target,com['g']),negative=int(dot(target,com['g'])<0)))
    write('versions.csv',launch)
    write('parts.csv',parts)
    write('availability.csv',curves)
    out=dict(late_cost=list(map(sum,zip(*fees))),srs_mse=replay_match(),
             version_cos=ci(avg(p['cos'] for p in launch if p['seed']==i) for i in range(12)),
             parts={},times={})
    for part in ['early','late']:
        out['parts'][part]=ci(avg(p['cos'] for p in parts if p['seed']==i and p['part']==part) for i in range(12))
    for m in METHODS:
        xs,ys=[],[]
        for i in range(12):
            eligible=[p for p in curves if p['method']==m and p['seed']==i]
            xs.append([p['success'] for p in eligible if p['t']<=horizon][-1])
            ys.append([p['success'] for p in eligible if p['logged']<=horizon][-1])
        out['times'][m]=dict(at=ci(xs),changed=sum(x!=y for x,y in zip(xs,ys)))
        if m=='first':
            base=xs
        if m in ('ledger','ht'):
            out['times'][m]['contrast']=ci(x-y for x,y in zip(xs,base))
    print(out)
    (ROOT/'diagnostics.json').write_text(json.dumps(out,indent=2))
