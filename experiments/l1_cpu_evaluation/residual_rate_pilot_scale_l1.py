"""Pilot-derived frozen NumPy test; not the original PyTorch training."""
import json
import numpy as np
SEED=6130
W=8; HEADS=2
EDGES=dict(A=(),B=((1,8),),C=((1,3),(1,5),(1,8)),D=((1,8),(4,8),(6,8)))
RATES=(0.,.25,.5,.75,1.)
def sample(rng,n,task,ood=False):
    order=rng.random((n,16)).argsort(1); p=np.empty_like(order); p[np.arange(n)[:,None],order]=np.roll(order,-1,axis=1)
    start=rng.integers(16,size=n); hops=np.ones(n,dtype=np.int64) if task=='memory' else rng.integers(5 if ood else 1,8 if ood else 5,size=n)
    src=rng.random((n,16)).argsort(1); dst=np.take_along_axis(p,src,1); target=p[np.arange(n),start]
    if task=='addition':
        active=rng.random((n,16)).argsort(1)<hops[:,None]; values=rng.integers(0,4,size=(n,16)); values[~active]=0
        dst=np.take_along_axis(values,src,1); target=values.sum(1)%4; start=np.zeros(n,dtype=np.int64)
    bits=((hops[:,None]>>np.arange(3))&1).astype('float32')
    return src,dst,start,bits,target

def make_data():
    batches=[sample(np.random.default_rng(9200000+11*SEED+k),n,'addition',ood) for k,(n,ood) in enumerate(((24,False),(12,False),(12,False),(12,True)))]
    return tuple(np.concatenate(v,axis=0) for v in zip(*batches))

def make_weights():
    g=np.random.default_rng(SEED)
    def weight(a,b):
        return g.uniform(-np.sqrt(6/(a+b)),np.sqrt(6/(a+b)),(a,b))
    return (g.normal(0,.2,(16,W)),g.normal(0,.2,(16,W)),g.normal(0,.2,(2,W)),weight(3,W),[(weight(W,3*W),weight(W,W)) if i%2==0 else (weight(W,4*W),weight(4*W,W)) for i in range(8)])
def norm(x):
    c=x-x.mean(axis=-1,keepdims=True)
    return c/np.sqrt((c*c).mean(axis=-1,keepdims=True)+1.e-5)
def features(data,params,top,r,profile=None,collect=False,gain=1.):
    src,dst,start,bits,_=data
    se,de,role,hop,ops=params
    x=np.concatenate([se[src]+de[dst]+role[0],(se[start]+bits@hop+role[1])[:,None]],axis=1)
    keep={}; measured=[]
    for i,(a,b) in enumerate(ops,1):
        z=norm(x)@a
        if i%2==1:
            Q,K,V=z.reshape(len(x),17,3,HEADS,W//HEADS).transpose(2,0,3,1,4)
            L=Q@K.swapaxes(-1,-2)/np.sqrt(W//HEADS)
            L[:,:,:-1,-1]=-np.inf
            E=np.exp(L-L.max(axis=-1,keepdims=True))
            z=((E/E.sum(axis=-1,keepdims=True))@V).transpose(0,2,1,3).reshape(len(x),17,W)
        else:
            z=.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3)))
        branch=z@b
        if collect:
            measured.append((float(np.sqrt(np.mean(branch[:24]**2))),float(np.sqrt(np.mean(x[:24]**2)))))
        if profile is None:
            y=gain*branch+r*x
        else:
            b0,s0=profile[i-1]
            assert min(b0,s0)>1.e-9
            y=b0*((1-r)*(gain*branch)/(gain*b0) + r*x/s0)
        for s,t in EDGES[top]:
            if t==i: y=y+.5*keep[s]
        keep[i]=y
        x=y
    z=norm(x[:,-1])
    H=np.column_stack([z,np.ones(len(z))])
    return (H,measured) if collect else H
def measure(data,params,top,r,profile):
    H=features(data,params,top,r,profile)
    Y=np.eye(4)[data[-1]]
    A=H[:24]; ridge=.2*np.eye(W+1); ridge[-1,-1]=0.
    Z=H@np.linalg.solve(A.T@A+ridge,A.T@Y[:24])
    sides=[(24,36),(36,48),(48,60)]
    return [float(np.mean((Z[a:b]-Y[a:b])**2)) for a,b in sides]+[int(np.sum(Z[a:b].argmax(1)==Y[a:b].argmax(1))) for a,b in sides[1:]]
data=make_data()
g=make_weights()
profiles={t:features(data,g,t,.5,collect=True)[1] for t in EDGES}
normal0=features(data,g,"D",.5,profiles["D"])
normal4=features(data,g,"D",.5,profiles["D"],gain=4)
raw0=features(data,g,"D",.5)
raw4=features(data,g,"D",.5,gain=4)
normal_diff=float(np.max(np.abs(normal0-normal4)))
raw_diff=float(np.max(np.abs(raw0-raw4)))
assert normal_diff<1.e-11 and raw_diff>1.e-3
score={t:np.array([measure(data,g,t,r,profiles[t]) for r in RATES]) for t in EDGES}
out={}
for t,x in score.items():
    j=int(np.argmin(x[:,0]))
    k=int(np.argmin(np.stack([v[:,0] for other,v in score.items() if other!=t]).mean(axis=0)))
    out[t]={"local_r":RATES[j],"transfer_r":RATES[k],"mse_id_ood_r0_r1_local_transfer":np.round(x[[0,4,j,k],1:3],8).tolist(),"correct_id_ood_r0_r1_local_transfer":x[[0,4,j,k],3:5].astype(int).tolist()}
print(json.dumps({"seed":SEED,"grid":RATES,"n_id_and_ood":12,"topologies":out,"gain4_normalized_max_abs":normal_diff,"gain4_native_max_abs":raw_diff},sort_keys=True))
