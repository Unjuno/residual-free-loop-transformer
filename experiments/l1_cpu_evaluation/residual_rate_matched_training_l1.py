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

def fit(X,Y,W,project,mode):
    W=[w.copy() for w in W]
    r=np.full(D,BASE)
    for step in range(STEPS):
        dW,_=grad(W,r,X[:32],Y[:32])
        for i in range(D):
            W[i]-=WLR*project(dW[i],i)
        if step%4==3:
            _,dR=grad(W,r,X[32:48],Y[32:48])
            dR+=2*REG*(r-BASE)/D
            if mode=="shared":
                r=np.clip(r-RLR*dR.mean(),0,1)
            elif mode=="layerwise":
                r=np.clip(r-RLR*dR,0,1)
    return [mse(W,r,X[a:b],Y[a:b]) for a,b in ((0,32),(32,48),(48,72))],r

out={}; errs=[]
for kind in KINDS:
    obs=[]
    for seed in (4401,4402,4403,4404):
        X,Y,W,project=problem(kind,seed)
        r=np.full(D,BASE); j=1; h=1e-6; e=np.eye(D)[j]
        _,dR=grad(W,r,X[32:48],Y[32:48])
        dW,_=grad(W,r,X[:32],Y[:32])
        dd=(mse(W,r+h*e,X[32:48],Y[32:48])-mse(W,r-h*e,X[32:48],Y[32:48]))/(2*h)
        P=project(np.eye(N),j)
        Wp=[w.copy() for w in W]; Wm=[w.copy() for w in W]
        Wp[j]+=h*P; Wm[j]-=h*P
        wd=(mse(Wp,r,X[:32],Y[:32])-mse(Wm,r,X[:32],Y[:32]))/(2*h)
        errs.extend([abs(dd-dR[j]),abs(wd-np.sum(P*dW[j]))])
        obs.append([fit(X,Y,W,project,m) for m in MODES])
    L=np.array([[v[0] for v in row] for row in obs])
    R=np.array([[v[1] for v in row] for row in obs])
    assert np.isfinite(L).all()
    out[kind]={"cases":len(obs),"means_train_cal_holdout":np.round(L.mean(axis=0),8).tolist(),"holdout_by_seed":np.round(L[:,:,2],8).tolist(),"mean_layer_rates":np.round(R.mean(axis=0),6).tolist(),"shared_beats_fixed":int(np.sum(L[:,1,2]<L[:,0,2])),"layerwise_beats_fixed":int(np.sum(L[:,2,2]<L[:,0,2])),"layerwise_beats_shared":int(np.sum(L[:,2,2]<L[:,1,2]))}
assert max(errs)<1.e-7
print(json.dumps({"modes":MODES,"families":out,"max_gradient_fd_error":max(errs)},sort_keys=True))
