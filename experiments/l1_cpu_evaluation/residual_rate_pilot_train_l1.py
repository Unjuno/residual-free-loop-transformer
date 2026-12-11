"""Trainable NumPy branches on the public pilot's modular-addition generator."""
import json
import numpy as np
SEED=7101
W=8; D=3; STEPS=64
MODES=("fixed","shared","layerwise")
R0=.6
ETA=.4; ER=.15
def sample(rng,n,task,ood=False):
    order=rng.random((n,16)).argsort(1); p=np.empty_like(order); p[np.arange(n)[:,None],order]=np.roll(order,-1,axis=1)
    start=rng.integers(16,size=n); hops=np.ones(n,dtype=np.int64) if task=='memory' else rng.integers(5 if ood else 1,8 if ood else 5,size=n)
    src=rng.random((n,16)).argsort(1); dst=np.take_along_axis(p,src,1); target=p[np.arange(n),start]
    if task=='addition':
        active=rng.random((n,16)).argsort(1)<hops[:,None]; values=rng.integers(0,4,size=(n,16)); values[~active]=0
        dst=np.take_along_axis(values,src,1); target=values.sum(1)%4; start=np.zeros(n,dtype=np.int64)
    bits=((hops[:,None]>>np.arange(3))&1).astype('float32')
    return src,dst,start,bits,target


def batch(n,k,ood):
    s,d,_,b,y=sample(np.random.default_rng(9720011+13*SEED+k),n,'addition',ood)
    values=np.empty_like(d)
    values[np.arange(n)[:,None],s]=d
    x=np.concatenate([np.eye(4)[values],np.broadcast_to(b[:,None],(n,16,3)),np.ones((n,16,1))],axis=-1)
    return x,np.eye(4)[y]
def predict(x,P,Wt,H,r):
    S=[x]; Z=[]; Q=[]
    for i,w in enumerate(Wt):
        q=P@x
        z=np.tanh(q@w)
        x=x+r[i]*z
        S.append(x);Z.append(z);Q.append(q)
    v=x.mean(axis=1)
    F=np.column_stack([v,np.ones(len(v))])
    L=F@H
    U=L-L.max(axis=1,keepdims=True)
    E=np.exp(U)
    return Z,Q,F,U,E/E.sum(axis=1,keepdims=True)
def value(b,P,Wt,H,r):
    x,y=b
    _,_,_,U,p=predict(x,P,Wt,H,r)
    ce=np.mean(np.log(np.exp(U).sum(axis=1))-np.sum(U*y,axis=1))
    return float(ce),int(np.sum(p.argmax(axis=1)==y.argmax(axis=1)))
def grad(b,P,Wt,H,r):
    x,y=b
    Z,Q,F,U,p=predict(x,P,Wt,H,r)
    out=(p-y)/len(y)
    gH=F.T@out
    G=np.broadcast_to((out@H[:-1].T)[:,None,:]/16.,x.shape).copy()
    gW=[None]*D;gr=np.zeros(D)
    for i in range(D-1,-1,-1):
        gr[i]=np.sum(G*Z[i])
        B=(1-Z[i]**2)*G*r[i]
        gW[i]=Q[i].reshape(-1,W).T@B.reshape(-1,W)
        G=G+P.T@(B@Wt[i].T)
    return gW,gH,gr
def run(P,W0,H0,m,b):
    train,cal,ide,ood=b
    ww=[u.copy() for u in W0];hh=H0.copy();rr=np.full(D,R0)
    for i in range(STEPS):
        dW,dH,_=grad(train,P,ww,hh,rr)
        for j in range(D):
            ww[j]-=ETA*dW[j]
        hh-=ETA*dH
        if i%4==3:
            _,_,dr=grad(cal,P,ww,hh,rr)
            if m=="shared":
                rr=np.clip(rr-ER*dr.mean(),0.,1.)
            if m=="layerwise":
                rr=np.clip(rr-ER*dr,0.,1.)
    return [value(v,P,ww,hh,rr) for v in (train,cal,ide,ood)],rr.tolist()
parts=(batch(64,0,False),batch(24,1,False),batch(48,2,False),batch(48,3,True))
g=np.random.default_rng(SEED)
W0=[g.normal(0,.3,(W,W))/np.sqrt(W) for _ in range(D)]
H0=g.normal(0,.3,(W+1,4))/np.sqrt(W)
I=np.eye(16)
P={"pooled_mix":.6*I+.4/16.,"cyclic_mix":.6*I+.2*np.roll(I,1,axis=0)+.2*np.roll(I,-1,axis=0)}
res={};fd_max=0.
for k,matrix in P.items():
    rr=np.full(D,R0);e=np.eye(D)[1];h=1e-6
    _,_,v=grad(parts[1],matrix,W0,H0,rr)
    fd=(value(parts[1],matrix,W0,H0,rr+h*e)[0]-value(parts[1],matrix,W0,H0,rr-h*e)[0])/(2*h)
    fd_max=max(fd_max,abs(fd-v[1]))
    res[k]={mode:run(matrix,W0,H0,mode,parts) for mode in MODES}
assert fd_max<1.e-7
print(json.dumps({"seed":SEED,"counts_train_cal_id_ood":[64,24,48,48],"max_fd_rate_error":fd_max,"results":res},sort_keys=True))
