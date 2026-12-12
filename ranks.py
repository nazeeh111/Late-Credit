"""Midrank utilities have a comparison decomposition. Assume independent pair coins."""
from fractions import Fraction as F

def rank_direction(observed, probs, *, joint):
    """observed[i] = (plus, minus, scalar noise). Omit common 1/(2 sigma)."""
    n=len(probs)
    if not n or any(not 0<p<=1 for p in probs):
        raise ValueError('positive probability required')
    def wins(a,b):
        return int(a>b)+F(a==b,2)
    total=F(0)
    for i,(a,b,z) in observed.items():
        for j,(c,d,_) in observed.items():
            pi=probs[i]*(probs[j] if joint and j!=i else 1)
            total+=z*(wins(a,c)+wins(a,d)-wins(b,c)-wins(b,d))/pi
    size=n if joint else len(observed)
    return total/(n*(2*size-1))

def example():
    pop=[(2,1,1),(3,0,1)]
    probs=[F(1),F(1,2)]
    branches=[dict(enumerate(pop[:k])) for k in [1,2]]
    return {key:[rank_direction(s,probs,joint=joint) for s in branches]
            for key,joint in [('naive',False),('comparison',True)]}

if __name__=='__main__':
    print(example())
