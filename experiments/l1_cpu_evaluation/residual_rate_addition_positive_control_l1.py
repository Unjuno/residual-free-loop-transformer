"""Predeclared learning and measurement controls on public RFLT addition batches."""
import json, math
import numpy as np
TRUTH=2*np.pi
STEPS=120
SEEDS=(8111,8112,8113)
def sample(rng,n,task,ood=False):
    order=rng.random((n,16)).argsort(1); p=np.empty_like(order); p[np.arange(n)[:,None],order]=np.roll(order,-1,axis=1)
    start=rng.integers(16,size=n); hops=np.ones(n,dtype=np.int64) if task=='memory' else rng.integers(5 if ood else 1,8 if ood else 5,size=n)
    src=rng.random((n,16)).argsort(1); dst=np.take_along_axis(p,src,1); target=p[np.arange(n),start]
    if task=='addition':
        active=rng.random((n,16)).argsort(1)<hops[:,None]; values=rng.integers(0,4,size=(n,16)); values[~active]=0
        dst=np.take_along_axis(values,src,1); target=values.sum(1)%4; start=np.zeros(n,dtype=np.int64)
    bits=((hops[:,None]>>np.arange(3))&1).astype('float32')
    return src,dst,start,bits,target


def data(seed,k,n,ood):
    _,dst,_,_,target=sample(np.random.default_rng(9021000+19*seed+k),n,'addition',ood)
    sums=dst.sum(axis=1)
    return sums/4.,np.eye(4)[target],sums%4
def soft(X,Y,H):
    G=np.column_stack([X,np.ones(len(X))])
    z=G@H
    z-=z.max(axis=1,keepdims=True)
    E=np.exp(z)
    p=E/E.sum(axis=1,keepdims=True)
    loss=np.log(E.sum(axis=1))-np.sum(Y*z,axis=1)
    return float(loss.mean()),int(np.sum(p.argmax(1)==Y.argmax(1))),G,p
def phase(x,a):
    return np.column_stack([np.cos(a*x),np.sin(a*x)])
def train_phase(tr,H0,a,fit_a):
    x,y,_=tr
    H=H0.copy()
    for _ in range(STEPS):
        Q=phase(x,a)
        _,_,G,p=soft(Q,y,H)
        d=(p-y)/len(y)
        v=d@H[:2].T
        da=np.sum(v*x[:,None]*np.column_stack([-Q[:,1],Q[:,0]]))
        H-=.35*G.T@d
        if fit_a:
            a-=.10*da
    return H,a
def plain(tr,g):
    x,y,_=tr
    X=np.column_stack([x/3.,np.ones(len(x))])
    W=g.normal(0,.25,(2,8)); H=g.normal(0,.15,(9,4))
    for _ in range(STEPS):
        Z=np.tanh(X@W)
        _,_,G,p=soft(Z,y,H)
        d=(p-y)/len(y)
        w=X.T@((d@H[:-1].T)*(1-Z*Z))
        W-=.35*w
        H-=.35*G.T@d
    return W,H
def evaluate(b,fn):
    x,y,_=b
    X,H=fn(x)
    a,c,_,_=soft(X,y,H)
    return [round(a,9),c]
def trial(seed):
    train=data(seed,0,192,False)
    held=[data(seed,1,96,False),data(seed,2,96,True)]
    x,y,_=train
    g=np.random.default_rng(seed); H0=g.normal(0,.15,(3,4))
    a0=TRUTH+(.85 if seed%2 else -.85)
    Q=phase(x,a0);_,_,_,p=soft(Q,y,H0)
    d=(p-y)/len(y)
    exact=np.sum((d@H0[:2].T)*x[:,None]*np.column_stack([-Q[:,1],Q[:,0]]))
    eps=1.e-6
    fd=(soft(phase(x,a0+eps),y,H0)[0]-soft(phase(x,a0-eps),y,H0)[0])/(2*eps)
    results={}
    for label,a,learn in (("init_phase_frozen",a0,False),("frequency_learned",a0,True),("exact_phase_control",TRUTH,False)):
        H,a=train_phase(train,H0,a,learn)
        results[label]={"alpha":round(float(a),9),"id_ood":[evaluate(b,lambda v:(phase(v,a),H)) for b in held]}
    W,H=plain(train,g)
    results["nonperiodic_tanh"]={"id_ood":[evaluate(b,lambda v:(np.tanh(np.column_stack([v/3.,np.ones(len(v))])@W),H)) for b in held]}
    majority=int(y.sum(axis=0).argmax())
    results["majority"]=[int(np.sum(v[1].argmax(1)==majority)) for v in held]
    results["label_oracle"]=[int(np.sum(v[1].argmax(1)==v[2])) for v in held]
    assert results["label_oracle"]==[96,96]
    assert abs(exact-fd)<1.e-7
    results["fd_error"]=float(abs(exact-fd))
    return results
out={str(s):trial(s) for s in SEEDS}
gaps=[v["frequency_learned"]["id_ood"][1][1]-v["init_phase_frozen"]["id_ood"][1][1] for v in out.values()]
passed=bool(all(v["frequency_learned"]["id_ood"][1][1]/96>=.80 and v["frequency_learned"]["id_ood"][1][1]>v["majority"][1] for v in out.values()) and min(gaps)>0 and np.mean(gaps)/96>=.05)
print(json.dumps({"seeds":out,"gate_pass":passed,"ood_improvement_points":float(np.mean(gaps)/.96)},sort_keys=True))
