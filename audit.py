"""After training only. Reuse completed work and pay for all missing references."""
from time import process_time, perf_counter
from hashlib import sha256
from train import OUT, read, save, fingerprint
from tasks import evaluate, panel

AUDITS = OUT.parent/'audit'

def audit(path):
    start,c=perf_counter(),process_time()
    data=read(path)
    assert data['code']==fingerprint()
    jobs={r['i']:r for r in data['jobs']}
    extra=[]
    def ensure(ids,w):
        for i in ids:
            r=jobs.get(i)
            if r and len(r['answers'])==2 and r['w']==w:
                continue
            extra.append(evaluate(data['seed'],i,w))
    for s in data['steps']:
        if 'src' in s:
            ensure(s['ids'],s['src'])
        if s['current']!=s.get('src'):
            ensure(s['ids'],s['current'])
    ref_cpu=process_time()-c
    scores=[panel(ch['w']) for ch in data['checks']]
    return dict(digest=sha256(path.read_bytes()).hexdigest(),extra=extra,scores=scores,
                ref_cpu=ref_cpu,cpu=process_time()-c,wall=perf_counter()-start)

if __name__=='__main__':
    AUDITS.mkdir(exist_ok=True)
    files=sorted(OUT.glob('*.json.gz'))
    assert len(files)==96
    for path in files:
        dest=AUDITS/path.name
        if dest.exists():
            assert read(dest)['digest']==sha256(path.read_bytes()).hexdigest()
            continue
        save(dest,audit(path))
        print(path.name,flush=True)
