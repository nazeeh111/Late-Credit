"""Verify receipts, recompute commits and aggregate by independent training seed."""
from collections import defaultdict
from csv import DictWriter
from hashlib import sha256
from math import sqrt
from statistics import fmean, stdev
from random import Random
import json
from estimators import mean_vector, dot, ht, cosine, sample_tail
from tasks import problem, verify, gradient, spec, INITIAL, N,K,STEPS
from train import METHODS, OUT, add, read, fingerprint
from audit import AUDITS

ROOT=OUT.parent

def write(name,rows):
    with (ROOT/name).open('w') as f:
        writer=DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def ci(xs):
    xs=list(xs)
    assert len(xs)==12
    return [fmean(xs),2.201*stdev(xs)/sqrt(len(xs))]

def summarize(path,horizon):
    run=read(path)
    audit=read(AUDITS/path.name)
    assert audit['digest']==sha256(path.read_bytes()).hexdigest()
    seed,m=run['seed'],run['method']
    assert run['code']==fingerprint() and len(run['steps'])==STEPS
    jobs={j['i']:j for j in run['jobs']}
    assert len(jobs)==len(run['jobs'])
    refs={}
    for j in run['jobs']+audit['extra']:
        key,z=spec(seed,j['i'])
        assert (key,z)==(j['key'],j['z'])
        task=problem(key)
        assert (task[1]==6)==j['rare']
        assert all(not a or verify(task,a) for a in j['answers'])
        if len(j['answers'])==2:
            refs[j['i'],tuple(j['w'])]=j
    assert all(0<=r['launch']<=r['arrival']<=r['received']<=run['wall'] for r in jobs.values())
    bystep=defaultdict(list)
    used=set()
    w=INITIAL
    for c in run['commits']:
        assert c['before']==w and not used.intersection(c['ids'])
        used.update(c['ids'])
        n=K if m=='first' else N
        g=ht([(gradient(jobs[i],.18 if m=='short' else 0),jobs[i].get('p',1))
              for i in c['ids']],n)
        assert g==c['g']
        w=add(w,g)
        assert w==c['after']
        bystep[c['step']].append(c)
    assert used=={i for i,r in jobs.items() if r['used']} and w==run['checks'][-1]['w']
    possible=admit=0
    comparisons=[]
    for t,s in enumerate(run['steps']):
        ids=s['ids']
        assert len(set(ids))==N
        cs=bystep[t]
        assert cs[0]['before']==s['current']
        if m=='ht':
            early=s['early']
            risk=early+[i for i in ids if i not in early]
            assert early==sorted(ids,key=lambda i:jobs[i]['received'])[:K]
            design=sample_tail(risk,K,.5,Random(f'coins/{seed}/{t}'))
            assert design==dict(s['design']) or all(list(v)==dict(s['design'])[i] for i,v in design.items())
            for i,(p,take) in design.items():
                assert (p,take)==(jobs[i]['p'],jobs[i]['used'])
        if m=='bounded':
            assert all(0<=t-jobs[i]['version']<=1 for i in ids)
        current=[refs[i,tuple(s['current'])] for i in ids]
        source=([refs[i,tuple(s['src'])] for i in ids] if 'src' in s else [jobs[i] for i in ids])
        for j in source:
            if j['rare'] and any(j['answers']):
                possible+=1
                admit+=j['i'] in used
        target=mean_vector(map(gradient,current))
        orig=mean_vector(map(gradient,source))
        estimate=[sum(col) for col in zip(*(c['g'] for c in cs))]
        c=cosine(target,estimate)
        comparisons.append(dict(seed=seed,method=m,step=t,source_cos=cosine(orig,estimate),
                                cos=c,negative=int(dot(target,estimate)<0),
                                zero_g=int(dot(estimate,estimate)==0),
                                zero_ref=int(dot(target,target)==0),
                                mse=sum((x-y)**2 for x,y in zip(estimate,target))))
    if m=='bounded':
        rejected=[j for j in jobs.values() if not j['used']]
        possible+=sum(j['rare'] and any(j['answers']) for j in rejected)
    curves=[]
    rare=set(audit['scores'][0]['rare'])
    ever=set()
    for ch,test in zip(run['checks'],audit['scores'],strict=True):
        won=set(test['ok'])
        ever.update(won&rare)
        curves.append(dict(seed=seed,method=m,step=ch['step'],time=ch['t'],
                           success=len(won)/128,rare=len(won&rare)/len(rare),
                           length=test['length']))
    def at(t):
        return [pt['success'] for pt in curves if pt['time']<=t][-1]
    auc=sum(pt['success']*max(0,min(end['time'],horizon)-pt['time'])
            for pt,end in zip(curves,curves[1:]+[dict(time=horizon)]))/horizon
    def avg(key):
        vals=[pt[key] for pt in comparisons if pt[key] is not None]
        return fmean(vals) if vals else None
    def fast(j):
        return not any(len(a)>1 for a in j['answers'])
    r=dict(seed=seed,method=m,final=curves[-1]['success'],at=at(horizon),auc=auc,
           rare=curves[-1]['rare'],ever=len(ever),kept=len(won&ever),
           admission=admit/possible,admit=admit,possible=possible,
           length=curves[-1]['length'],cos=avg('cos'),source_cos=avg('source_cos'),
           negative=avg('negative'),zero_g=avg('zero_g'),zero_ref=avg('zero_ref'),mse=avg('mse'),
           wall=run['wall'],cpu=run['coordinator_cpu']+sum(j['cpu'] for j in jobs.values()),
           worker_seconds=sum(j['seconds'] for j in jobs.values()),
           unused_cpu=sum(j['cpu'] for j in jobs.values() if not j['used']),
           late_cpu=sum(j['cpu'] for j in jobs.values() if j.get('p',1)<1 and m in ['ht','first']),
           launches=len(jobs),accepted=len(used),cancelled=sum(len(j['answers'])<2 for j in jobs.values()),
           old=sum(j.get('age',0)>1 for j in jobs.values()),
           lag_one=sum(j.get('age',0)==1 for j in jobs.values()),
           audit_pairs=len(audit['extra']),audit_cpu=audit['cpu'],audit_wall=audit['wall'],
           accel_h=run['accelerator_hours'])
    if m=='sync':
        for j in jobs.values():
            timings[0 if fast(j) else 1].append(j['seconds'])
    return r,curves,comparisons

timings=[[],[]]
if __name__=='__main__':
    paths=sorted(OUT.glob('*.json.gz'))
    assert len(paths)==96
    horizon=min(read(path)['wall'] for path in paths)
    rows,curves,comps=[],[],[]
    for path in paths:
        r,c,d=summarize(path,horizon)
        rows.append(r)
        curves.extend(c)
        comps.extend(d)
    write('seeds.csv',rows)
    write('curves.csv',curves)
    write('directions.csv',comps)
    vals={m:{k:[r[k] for r in rows if r['method']==m] for k in rows[0] if k not in ('method','seed')}
          for m in METHODS}
    stats={m:{k:ci(xs) for k,xs in v.items()} for m,v in vals.items()}
    contrasts={m:{k:ci(x-y for x,y in zip(xs,vals['first'][k])) for k,xs in v.items()}
               for m,v in vals.items()}
    totals={k:sum(r[k] for r in rows) for k in ['wall','cpu','audit_cpu','audit_wall','audit_pairs',
                'accepted','launches','unused_cpu','accel_h','cancelled','old','lag_one']}
    report=dict(horizon=horizon,stats=stats,vs_first=contrasts,totals=totals,
                sync_pair_seconds=[fmean(x) for x in timings])
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(horizon,totals,report['sync_pair_seconds'])
    for m,s in stats.items():
        print(m,' '.join(f'{k}={s[k][0]:.4f}±{s[k][1]:.4f}' for k in
              ['final','at','auc','rare','admission','cos','source_cos','wall','cpu','zero_g','negative']))
    for m in ['ht','ledger','thin','sync']:
        print(m,'vs first', {k:contrasts[m][k] for k in ['final','at','rare','auc']})
