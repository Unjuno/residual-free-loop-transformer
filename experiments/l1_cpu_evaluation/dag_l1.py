"""Finite DAG adjoint propagation audit; FP64 linear model, no neural training."""
import itertools, json
from pathlib import Path
import numpy as np
EDGES={'A':(), 'B':((1,8),), 'C':((1,3),(1,5),(1,8)), 'D':((1,8),(4,8),(6,8))}
SEEDS=(6130,6131,6132)
ALPHA=0.5

def mat(top,resid,seed):
    rng=np.random.default_rng(seed); n=8; d=4; W=np.zeros((n*d,n*d)); M=np.zeros_like(W)
    for j in range(1,n):
        W[j*d:(j+1)*d,(j-1)*d:j*d]=rng.normal(0,0.4,(d,d))+resid*np.eye(d)
    for s,t in EDGES[top]: M[(t-1)*d:t*d,(s-1)*d:s*d]=ALPHA*np.eye(d)
    return W,M,rng.normal(size=n*d),rng.normal(size=d)

def check():
    rows=[]; eye=np.eye(32)
    for top,r,seed in itertools.product(EDGES,(0,1),SEEDS):
        W,M,theta,target=mat(top,r,seed); J=W+M; inv=np.linalg.solve(eye-J,eye); h=inv@theta
        err=h[-4:]-target; b=np.r_[np.zeros(28),err]; exact=inv.T@b
        assert np.max(np.abs(np.linalg.matrix_power(J,8)))==0
        loss=lambda t: .5*np.linalg.norm((inv@t)[-4:]-target)**2
        modes=['exact'] if top=='A' else ['exact','gain2']+(['mean'] if top=='C' else [])
        for mode in modes:
            T=W+M*({'exact':1,'gain2':2,'mean':1/3}[mode]); v=np.zeros(32)
            for k in range(1,9):
                v=b+T.T@v
                if k not in (1,2,3,4,8): continue
                assert np.linalg.norm(v)>0
                cosine=float(exact@v/(np.linalg.norm(exact)*np.linalg.norm(v))); rel=float(np.linalg.norm(v-exact)/np.linalg.norm(exact))
                delta=float(loss(theta-0.001*v/np.linalg.norm(v))-loss(theta))
                rows.append(dict(top=top,resid=r,seed=seed,mode=mode,k=k,rel=rel,cos=cosine,delta=delta))
                if mode=='exact' and k==8: assert rel<1e-12
    return rows

# Runtime adaptation: stdout instead of a writable local results file.
rows=check()
at8=[r for r in rows if r["k"]==8]
w,m,theta,target=mat('C',1,6130)
J=w+m
I=np.eye(32)
h=np.linalg.solve(I-J,theta)
b=np.r_[np.zeros(28),h[-4:]-target]
v=np.linalg.solve((I-J).T,b)
back=np.zeros(32)
for i in reversed(range(8)):
    sl=slice(4*i,4*i+4)
    back[sl]=b[sl]+J[4*(i+1):,sl].T @ back[4*(i+1):]
rev=float(np.linalg.norm(back-v)/np.linalg.norm(v))
direction=np.arange(1.,33.);direction/=np.linalg.norm(direction)
def E(t):
    d=np.linalg.solve(I-J,t)[-4:]-target
    return .5*(d@d)
eps=1e-5
fd=float((E(theta+eps*direction)-E(theta-eps*direction))/(2*eps))
assert len(rows)==240 and rev<1e-12 and abs(fd-v@direction)<2e-8
out={"rows":len(rows),"exact_max_relative_k8":max(r["rel"] for r in at8 if r["mode"]=="exact"),
     "reverse_recurrence_rel":rev,"directional_fd":fd,"directional_vjp":float(v@direction),
     "num_virtual_increases":sum(r["delta"]>0 for r in rows),
     "k8":{mode:{"cases":len(a),"median_relative_error":float(np.median([r["rel"] for r in a])),
                  "min_cosine":min(r["cos"] for r in a)}
            for mode in ("exact","gain2","mean") if (a:=[r for r in at8 if r["mode"]==mode])}}
print(json.dumps(out,sort_keys=True,allow_nan=False))
