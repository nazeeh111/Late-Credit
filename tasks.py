"""Two certificate tasks. The policy selects a search, never sees the witness."""
from itertools import combinations
from random import Random
from time import perf_counter, process_time
from functools import reduce
from operator import xor
from estimators import dot

N, K, STEPS, WORKERS = 12, 6, 36, 6
SIGMA, LR = .55, .23
INITIAL = [-.38, 0., 0., 0., 0., 0., 0.]
BASE = 1 << 40

def problem(key):
    rng = Random('input/'+str(key))
    family = rng.randrange(2)
    group = rng.randrange(8)
    size = 6 if group == 0 else 4
    long = group < 4
    numbers = tuple(rng.sample(range(BASE,2*BASE),18))
    chosen = rng.sample(numbers,size if long else 1)
    goal = sum(chosen) if not family else reduce(xor,chosen)
    # Observable goal magnitude relative to the input scale.
    signal = (goal/BASE - 3.5)/2.5 if not family else (1-goal/BASE)*2
    features = [1.,signal if not family else 0.,signal if family else 0.,
                1. if family else -1., float(size==6),rng.uniform(-1,1),rng.uniform(-1,1)]
    return family,size,numbers,goal,features

def verify(task, answer):
    family,k,nums,goal,_ = task
    if len(answer) not in (1,k) or len(set(answer)) != len(answer):
        return False
    if any(type(i) is not int or not 0<=i<len(nums) for i in answer):
        return False
    vals = [nums[i] for i in answer]
    return (sum(vals) if not family else reduce(xor, vals)) == goal

def solve(task, w, stop=None):
    family,k,nums,goal,x = task
    width = k if dot(w,x)>0 else 1
    if width==k and BASE<=goal<2*BASE:
        # Even XOR cancels the high bit. The smallest k-sum exceeds this goal.
        return ()
    for j,c in enumerate(combinations(range(len(nums)),width)):
        if stop and j%256==0 and stop():
            return None
        vals = (nums[i] for i in c)
        if (reduce(xor,vals) if family else sum(vals)) == goal:
            return c
    return ()

def spec(seed, i):
    rng = Random(f'noise/{seed}/{i}')
    return f'train/{seed}/{i}', [rng.gauss(0,1) for _ in INITIAL]

def gradient(row, penalty=0.):
    a,b = row['answers']
    reward = lambda ans: int(bool(ans))-penalty*len(ans)
    return [(reward(a)-reward(b))*z/(2*SIGMA) for z in row['z']]

def evaluate(seed,i,w,stop=None):
    t,c = perf_counter(), process_time()
    key,z = spec(seed,i)
    task = problem(key)
    answers = []
    for sign in (1,-1):
        ans = solve(task,[x+sign*SIGMA*u for x,u in zip(w,z)],stop)
        if ans is None:
            break
        assert not ans or verify(task,ans)
        answers.append(ans)
    return dict(i=i, key=key, z=z, family=task[0], rare=task[1]==6, w=w,
                answers=answers, seconds=perf_counter()-t, cpu=process_time()-c)

def panel(w):
    ok,rare,lengths = [],[],[]
    for i in range(128):
        task = problem(f'test/{i}')
        if task[1]==6:
            rare.append(i)
        ans = solve(task,w)
        if verify(task,ans):
            ok.append(i)
        lengths.append(len(ans))
    return dict(ok=ok,rare=rare,length=sum(lengths)/len(lengths))

if __name__=='__main__':
    t=perf_counter()
    test = panel(INITIAL)
    print('test',len(test['ok']),len(test['rare']),perf_counter()-t)
    rows = [evaluate(0,i,INITIAL) for i in range(120)]
    print('pairs',sum(r['cpu'] for r in rows),sum(r['rare'] for r in rows))
