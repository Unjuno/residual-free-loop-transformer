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

import math
FAMILIES=("dense_tanh","cyclic_conv_tanh","frozen_attention_values")
BASE=np.full(DEPTH,.5)
def coefficients(cases,r,i):
    z=r.copy()
    c=[]
    for J,T in cases:
        den=val(J,T,BASE)
        z[i]=0.; P=chain(J,z)-T
        z[i]=1.; V=chain(J,z)-T-P
        penalty_constant=LAMBDA*(.25+sum((r[k]-.5)**2 for k in range(DEPTH) if k!=i))
        c.append([(np.sum(V*V)+LAMBDA)/den,(2*np.sum(P*V)-LAMBDA)/den,(np.sum(P*P)+penalty_constant)/den])
    return np.array(c)
def roots(a,b,c):
    if abs(a)<1.e-12:
        return [] if abs(b)<1.e-12 else [-c/b]
    d=b*b-4*a*c
    return [] if d<0 else [(-b-math.sqrt(d))/(2*a),(-b+math.sqrt(d))/(2*a)]
def trace(cases,r):
    return np.array([val(J,T,r)/val(J,T,BASE) for J,T in cases])
grid=np.linspace(0,1,257)
maxgap=0.; maxup=0.
def optimize(cases,mode):
    global maxgap,maxup
    r=BASE.copy()
    for k in range(12):
        for i in range(DEPTH):
            Q=coefficients(cases,r,i)
            before=trace(cases,r)
            if mode=="mean":
                a,b,c=Q.mean(axis=0)
                r[i]=np.clip(-b/(2*a),0,1)
                after=trace(cases,r)
                maxup=max(maxup,float(after.mean()-before.mean()))
            else:
                cands=[0.,1.]
                for j,(a,b,c) in enumerate(Q):
                    cands.append(-b/(2*a))
                    for w in Q[:j]:
                        cands.extend(roots(*(Q[j]-w)))
                def obj(t):
                    return float(np.max(Q[:,0]*t*t+Q[:,1]*t+Q[:,2]))
                r[i]=min((v for v in cands if 0.<=v<=1.),key=obj)
                grid_best=float(np.min(np.max(Q[:,0,None]*grid**2+Q[:,1,None]*grid+Q[:,2,None],axis=0)))
                maxgap=max(maxgap,obj(r[i])-grid_best)
                maxup=max(maxup,float(trace(cases,r).max()-before.max()))
    return r
rows=[]
for s in (6301,6302,6303,6304):
    items=[data(f,s) for f in FAMILIES]
    for i in range(len(items)):
        cal=[x for j,x in enumerate(items) if j!=i]
        m=optimize(cal,"mean")
        w=optimize(cal,"worst")
        rows.append([float(trace(cal,m).max()),float(trace(cal,w).max()),float(trace(items[i:i+1],m)[0]),float(trace(items[i:i+1],w)[0])])
v=np.array(rows)
assert maxgap<1.e-11 and maxup<1.e-11
print(json.dumps({"baseline_normalized_to":1.,"cases":len(rows),"columns":["cal_worst_mean_objective","cal_worst_minimax","heldout_mean_objective","heldout_minimax"],"means":np.round(v.mean(axis=0),9).tolist(),"cal_minimax_beats_mean":int(np.sum(v[:,1]<v[:,0]-1e-10)),"heldout_minimax_beats_mean":int(np.sum(v[:,3]<v[:,2]-1e-10)),"coordinate_grid_max_excess":maxgap,"coordinate_max_increase":maxup},sort_keys=True))
