"""Bounded L1 probe for layer rates on frozen linearized branch operators."""
import json
import numpy as np

GRID=np.linspace(0,1,9)
LAMBDA=.03
N=6
DEPTH=3

def chain(J,r):
    P=np.eye(N)
    for A,t in zip(J,r):
        P=(np.eye(N)+t*A)@P
    return P

def val(J,T,r):
    E=chain(J,r)-T
    return float(np.sum(E*E)+LAMBDA*np.sum((r-.5)**2))

def coordinate(J,T,r,i):
    t=r.copy()
    t[i]=0
    P0=chain(J,t)
    t[i]=1
    A=chain(J,t)-P0
    q=float(np.sum(A*A)+LAMBDA)
    h=float(np.sum(A*(T-P0))+LAMBDA*.5)
    return np.clip(h/q,0,1)

def data(family,seed):
    rng=np.random.default_rng(seed)
    J=[]
    for i in range(DEPTH):
        x=rng.normal(size=N)
        if family=="dense_tanh":
            W=rng.normal(size=(N,N))/np.sqrt(N)
            D=(1-np.tanh(W@x)**2)[:,None]*W
        elif family=="cyclic_conv_tanh":
            k=rng.normal(size=3)/np.sqrt(3)
            W=sum(k[a]*np.roll(np.eye(N),a-1,axis=0) for a in range(3))
            D=(1-np.tanh(W@x)**2)[:,None]*W
        else:
            Q=rng.normal(size=(N,2))
            K=rng.normal(size=(N,2))
            logits=Q@K.T/np.sqrt(2.)
            E=np.exp(logits-logits.max(axis=1,keepdims=True))
            # Derivative with respect to values only; Q and K are fixed.
            D=(E/E.sum(axis=1,keepdims=True))*rng.choice([-1.,1.])
        J.append(D)
    # Independent teaching map; it is not constructed from an optimal rate.
    T=np.eye(N)+.35*rng.normal(size=(N,N))/np.sqrt(N)
    return J,T

def fit(J,T):
    fixed=np.array([.5]*DEPTH)
    uniform=min((val(J,T,np.array([t]*DEPTH)),float(t)) for t in GRID)
    # Distribute the target change evenly as a local first-order proxy.
    H=(T-np.eye(N))/DEPTH
    local=np.array([np.clip((np.sum(D*H)+LAMBDA*.5)/(np.sum(D*D)+LAMBDA),0,1) for D in J])
    r=fixed.copy()
    prev=val(J,T,r)
    gap=0.
    max_kkt=0.
    for sweep in range(24):
        for i in range(DEPTH):
            r[i]=coordinate(J,T,r,i)
            now=val(J,T,r)
            gap=max(gap,now-prev)
            prev=now
    for i in range(DEPTH):
        max_kkt=max(max_kkt,abs(r[i]-coordinate(J,T,r,i)))
    # Complete independent coarse grid; not a certificate of global optimality.
    grid=min(val(J,T,np.array([a,b,c])) for a in GRID for b in GRID for c in GRID)
    return [val(J,T,fixed),uniform[0],val(J,T,local),prev,grid,gap,max_kkt]

out={}
for family in ("dense_tanh","cyclic_conv_tanh","frozen_attention_values"):
    scores=np.array([fit(*data(family,s)) for s in (1701,1702,1703,1704)])
    assert scores[:,5].max()<1e-12
    assert np.all(scores[:,3]<=scores[:,0]+1e-12)
    out[family]={"n":len(scores),"mean_obj_fixed_uniform_local_coordinate_grid":np.round(scores[:,:5].mean(axis=0),9).tolist(),"beats_local":int(np.sum(scores[:,3]<scores[:,2]-1e-12)),"beats_uniform_grid":int(np.sum(scores[:,3]<scores[:,1]-1e-12)),"above_full_grid":int(np.sum(scores[:,3]>scores[:,4]+1e-12)),"max_coordinate_change_after_24_sweeps":float(scores[:,6].max())}
print(json.dumps({"numpy":np.__version__,"families":out},sort_keys=True))
