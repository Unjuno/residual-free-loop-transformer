"""Small matched synthetic learning task for comparing residual-rate policies."""
import json
import numpy as np
N=6; D=3; STEPS=80
BASE=.5; WLR=.25; RLR=.20; REG=.01
KINDS=("dense","cyclic_conv","fixed_qk_mixer")
MODES=("fixed","shared","layerwise")

def pred(W,r,x):
    h=[x]; z=[]
    for w,t in zip(W,r):
        z.append(np.tanh(x@w))
        x=x+t*z[-1]; h.append(x)
    return h,z

def mse(W,r,X,Y):
    return float(np.mean((pred(W,r,X)[0][-1]-Y)**2))

def grad(W,r,X,Y):
    H,Z=pred(W,r,X)
    U=H[-1]-Y
    G=2*U/U.size
    dR=np.zeros(D); dW=[None]*D
    for i in range(D-1,-1,-1):
        Z_i=Z[i]
        dR[i]=np.sum(G*Z_i)
        B=(1-Z_i**2)*G*r[i]
        dW[i]=H[i].T@B
        G=G+B@W[i].T
    return dW,dR

def problem(kind,seed):
    g=np.random.default_rng(seed)
    X=g.normal(size=(72,N))
    V=g.normal(size=(N,N))/np.sqrt(N)
    U=g.normal(size=(N,N))/np.sqrt(N)
    Y=X+.7*np.tanh(X@V)+.4*np.tanh(X@U)
    basis=np.array([np.roll(np.eye(N),j-1,axis=0) for j in range(3)])
    Ms=[]
    for i in range(D):
        Q=g.normal(size=(N,2)); K=g.normal(size=(N,2))
        S=Q@K.T/np.sqrt(2)
        E=np.exp(S-S.max(axis=1,keepdims=True)); Ms.append(E/E.sum(axis=1,keepdims=True))
    def project(A,i):
        if kind=="dense":
            return A
        if kind=="cyclic_conv":
            return np.sum(basis*np.sum(basis*A,axis=(1,2))[:,None,None]/N,axis=0)
        M=Ms[i]
        return M*(np.sum(M*A,axis=0)/np.sum(M*M,axis=0))
    W=[project(.4*g.normal(size=(N,N))/np.sqrt(N),i) for i in range(D)]
    return X,Y,W,project

# New seeds; split and all policies were set before looking at holdout.
LAM=.10
STAGE=40
GRID=np.linspace(0.,1.,9)
MODES=("fixed","tuned_shared","free_layerwise","shrunk_layerwise")

def train(W,r,project,X,Y):
    W=[w.copy() for w in W]
    for _ in range(STAGE):
        dW,_=grad(W,r,X[:32],Y[:32])
        for i in range(D):
            W[i]-=WLR*project(dW[i],i)
    return W

def choose(W,X,Y,n,mode):
    x=X[32:32+n]; y=Y[32:32+n]
    r=np.full(D,BASE)
    if mode=="fixed":
        return r
    if mode=="tuned_shared":
        return min((mse(W,r*0+t,x,y),float(t)) for t in GRID)[1]+r*0
    lam=LAM if mode=="shrunk_layerwise" else 0.
    def J(a):
        return mse(W,a,x,y)+lam*np.mean((a-a.mean())**2)
    best=r.copy()
    score=J(r)
    for _ in range(8):
        _,dr=grad(W,r,x,y)
        dr+=2*lam*(r-r.mean())/D
        r=np.clip(r-dr,0,1)
        s=J(r)
        if s<score:
            best=r.copy();score=s
    return best

out={}
for family in KINDS:
    rows={4:[],16:[]}
    for seed in (5801,5802,5803,5804):
        X,Y,W,p=problem(family,seed)
        warm=train(W,np.full(D,BASE),p,X,Y)
        for n in (4,16):
            results=[]
            for m in MODES:
                rates=choose(warm,X,Y,n,m)
                w=train(warm,rates,p,X,Y)
                results.append((mse(w,rates,X[48:],Y[48:]),float(rates.std())))
            rows[n].append(results)
    ans={}
    for k,rs in rows.items():
        v=np.array(rs); L=v[:,:,0]
        assert np.isfinite(L).all()
        ans[k]={"n":len(rs),"holdout_mean":np.round(L.mean(axis=0),8).tolist(),"rates_sd_mean":np.round(v[:,:,1].mean(axis=0),6).tolist(),"vs_fixed_wins":np.sum(L[:,1:]<L[:,:1]-1e-12,axis=0).tolist(),"shrink_beats_free":int(np.sum(L[:,3]<L[:,2]-1e-12)),"shrink_beats_tuned_shared":int(np.sum(L[:,3]<L[:,1]-1e-12))}
    out[family]=ans
print(json.dumps({"modes":MODES,"families":out,"shrink":LAM},sort_keys=True))
