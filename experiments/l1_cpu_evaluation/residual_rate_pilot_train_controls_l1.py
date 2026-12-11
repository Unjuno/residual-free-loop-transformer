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

out={}
for SEED in (7101,7102,7103):
    tr=batch(64,0,False); ys=tr[1].argmax(1)
    majority=int(np.argmax(np.bincount(ys,minlength=4)))
    rows=[]
    for k,ood in ((2,False),(3,True)):
        x,y=batch(48,k,ood)
        lab=np.argmax(y,axis=1)
        exact=np.argmax(x[:,:,:4],axis=-1).sum(axis=1)%4
        rows.append({"majority_class":majority,"majority_correct":int(np.sum(lab==majority)),"oracle_correct":int(np.sum(lab==exact))})
        assert np.all(lab==exact)
    out[str(SEED)]=rows
print(json.dumps(out,sort_keys=True))
