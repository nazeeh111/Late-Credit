"""Run a local asynchronous ES experiment. All times are monotonic seconds."""
import gzip, json, multiprocessing as mp, platform
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from queue import Queue
from random import Random
from time import perf_counter, process_time
from estimators import gate, ht, sample_tail
from tasks import N,K,STEPS,WORKERS,INITIAL,LR,evaluate,gradient

METHODS = ['sync','bounded','first','thin','ht','ledger','lag','short']
OUT = Path('results/live')

def init_worker(bits):
    global cancel
    cancel = bits

def job(seed,i,w):
    return evaluate(seed,i,w,lambda:cancel[i])

def add(w,g):
    return [x+LR*u for x,u in zip(w,g,strict=True)]

def fingerprint():
    return sha256(b''.join(Path(s+'.py').read_bytes() for s in
                           ('tasks','estimators','train'))).hexdigest()

class Run:
    def __init__(self,seed,method,pool,bits):
        self.seed,self.method,self.pool,self.bits = seed,method,pool,bits
        self.events = Queue()
        self.w = INITIAL
        self.jobs,self.steps,self.commits = {},[],[]
        self.checks = [dict(t=0.,w=self.w,step=0)]
        self.pending = set()
        self.t0 = perf_counter()

    def now(self):
        return perf_counter()-self.t0

    def launch(self,i,w,version):
        self.bits[i]=0
        self.jobs[i]=dict(version=version,launch=self.now(),used=False)
        self.pending.add(i)
        future=self.pool.submit(job,self.seed,i,w)
        future.add_done_callback(lambda f:self.events.put((i,self.now(),f)))

    def receive(self):
        i,t,f=self.events.get(timeout=60)
        self.pending.remove(i)
        self.jobs[i].update(f.result(),arrival=t,received=self.now())
        return i

    def commit(self,ids,n,step,part='all'):
        rows=[self.jobs[i] for i in ids]
        assert all(not r['used'] and len(r['answers'])==2 for r in rows)
        penalty=.18 if self.method=='short' else 0
        g=ht([(gradient(r,penalty),r.get('p',1.)) for r in rows],n)
        for r in rows:
            r.update(used=True,commit=len(self.commits))
        old=self.w
        self.w=add(old,g)
        self.commits.append(dict(ids=ids,g=g,before=old,after=self.w,
                                 step=step,part=part,t=self.now()))

    def checkpoint(self):
        if len(self.steps)%6==0:
            self.checks.append(dict(t=self.now(),w=self.w,step=len(self.steps)))

    def continuous(self):
        # Refill on each receipt. Versions only change on accepted batches of N.
        i=0
        for _ in range(WORKERS):
            self.launch(i,self.w,0)
            i+=1
        accepted=[]
        while len(self.steps)<STEPS:
            j=self.receive()
            age=len(self.steps)-self.jobs[j]['version']
            self.jobs[j]['age']=age
            if age<=1:
                accepted.append(j)
            if len(accepted)==N:
                self.steps.append(dict(ids=accepted,current=self.w))
                self.commit(accepted,N,len(self.steps)-1)
                self.checkpoint()
                accepted=[]
            if len(self.steps)<STEPS:
                self.launch(i,self.w,len(self.steps))
                i+=1

    def cohorts(self):
        prev=None
        lagged=INITIAL
        for step in range(STEPS):
            ids=list(range(step*N,(step+1)*N))
            src=lagged if self.method=='lag' else self.w
            lagged=self.w
            rng=Random(f'coins/{self.seed}/{step}')
            launched=rng.sample(ids,K) if self.method=='thin' else ids
            source_version=len(self.commits)-int(self.method=='lag' and step>0)
            for i in launched:
                self.launch(i,src,source_version)
            order=[]
            # During overlap, buffer new receipts until the preceding tail closes.
            if prev is not None:
                while any(i in self.pending for i in prev):
                    j=self.receive()
                    if j in launched:
                        order.append(j)
                self.commit(prev,N,step-1,'late')
                self.checkpoint()
            while len(order)<K:
                order.append(self.receive())
            early=order[:K]
            rest=[i for i in ids if i not in early]
            record=dict(ids=ids,current=self.w,src=src,early=early,cut=self.now())
            self.steps.append(record)
            if self.method=='ledger':
                self.commit(early,N,step,'early')
                prev=rest
                continue
            if self.method in ('first','ht','thin'):
                if self.method=='ht':
                    design=sample_tail(early+rest,K,.5,rng)
                elif self.method=='first':
                    design={i:(float(i in early),i in early) for i in ids}
                else:
                    design={i:(K/N,i in launched) for i in ids}
                record['design']=list(design.items())
                for i,(p,take) in design.items():
                    if i in launched:
                        self.jobs[i].update(p=p,selected=take)
                        if not take:
                            self.bits[i]=1
                chosen=[i for i,(p,take) in design.items() if take]
                while any(i in self.pending for i in chosen):
                    self.receive()
                self.commit(chosen,K if self.method=='first' else N,step)
            else:
                while self.pending:
                    self.receive()
                self.commit(ids,N,step)
            # Drain rejected work too, including races which completed after cutoff.
            while self.pending:
                self.receive()
            self.checkpoint()
        if prev is not None:
            while self.pending:
                self.receive()
            self.commit(prev,N,STEPS-1,'late')
            self.checkpoint()

    def run(self):
        c=process_time()
        if self.method=='bounded':
            self.continuous()
        else:
            self.cohorts()
        while self.pending:
            self.receive()
        wall=self.now()
        assert len(self.checks)==7 and self.checks[-1]['w']==self.w
        return dict(seed=self.seed,method=self.method,jobs=list(self.jobs.values()),
                    steps=self.steps,commits=self.commits,checks=self.checks,wall=wall,
                    coordinator_cpu=process_time()-c,accelerator_hours=0,
                    platform=platform.platform(),python=platform.python_version(),
                    workers=WORKERS,code=fingerprint())

def save(path,data):
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',compresslevel=3) as f:
        json.dump(data,f,separators=(',',':'),allow_nan=False)
    tmp.replace(path)

def read(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)

def main():
    if not __debug__:
        raise RuntimeError('checks require assertions')
    assert gate()==json.loads(Path('results/gate.json').read_text())
    assert len(json.loads(Path('results/replay.json').read_text())['records'])==288
    OUT.mkdir(parents=True,exist_ok=True)
    bits=mp.RawArray('b',N*STEPS*3)
    with ProcessPoolExecutor(WORKERS,initializer=init_worker,initargs=(bits,)) as pool:
        list(pool.map(abs,range(WORKERS)))
        for seed in range(12):
            methods=METHODS.copy()
            Random(f'block/{seed}').shuffle(methods)
            for method in methods:
                file=OUT/f'{seed:02}-{method}.json.gz'
                if file.exists():
                    old=read(file)
                    assert (old['seed'],old['method'],old['code'])==(seed,method,fingerprint())
                    continue
                run=Run(seed,method,pool,bits).run()
                save(file,run)
                print(seed,method,len(run['jobs']),round(run['wall'],4),flush=True)

if __name__=='__main__':
    main()
