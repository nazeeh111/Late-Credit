"""Rebuild complete pairs from the public witness table and replay all masks."""
import csv
import gzip
import json
import os
from hashlib import sha256
from pathlib import Path
import tempfile
from contextlib import contextmanager

from tasks import INITIAL, problem, spec, verify
from replay import replay
from preflight import check

BASE = Path(__file__).resolve().parent
WEIGHTS = (INITIAL, [-.2,.35,.35,0,.1,0,0], [0,.9,.9,0,.3,0,0])


def frozen():
    out=[[] for _ in range(96)]
    with (BASE/'results/frozen.csv').open() as f:
        for j,i,a,b,wall,cpu in list(csv.reader(f))[1:]:
            j,i,a,b=map(int,(j,i,a,b))
            assert 0<=j<96 and i==len(out[j]) and 0<=a<2**18 and 0<=b<2**18
            key,z=spec(1000+j,i)
            task=problem(key)
            answers=[[k for k in range(18) if bits>>k&1] for bits in (a,b)]
            assert all(not v or verify(task,v) for v in answers)
            out[j].append(dict(i=i,key=key,z=z,family=task[0],rare=task[1]==6,
                w=WEIGHTS[j%3],answers=answers,seconds=float(wall),cpu=float(cpu)))
    assert all(len(row)==12 for row in out)
    return out


def materialize(root):
    data=frozen()
    ref=json.loads((BASE/'results/reference.json').read_text())
    result=replay(data)
    raw=json.dumps(result,sort_keys=True,separators=(',',':')).encode()
    assert sha256(raw).hexdigest()==ref['records'] and len(result)==ref['n']==288
    target=root/'results'
    target.mkdir(parents=True,exist_ok=True)
    with gzip.open(target/'frozen.json.gz','wt') as f:
        json.dump(data,f)
    (target/'gate.json').write_bytes((BASE/'results/gate.json').read_bytes())
    (target/'replay.json').write_text(json.dumps(dict(
        records=result,job_cpu=sum(r['cpu'] for c in data for r in c))))


@contextmanager
def directory(root):
    previous=Path.cwd()
    try:
        os.chdir(root)
        yield
    finally:
        os.chdir(previous)


def verify_study():
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    work=BASE/'work'
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work,ignore_cleanup_errors=True) as d:
        materialize(Path(d))
        with directory(d):
            proof=check()
    return proof


if __name__=='__main__':
    result=verify_study()
    print(json.dumps(dict(example=result['example'], complete_replays=len(result['designs']),
                          max_coordinate_error=result['max_error']),indent=2))
