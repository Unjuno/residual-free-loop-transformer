"""Fixed full trainable residual sweep, one declared seed per L1 job."""
import json
import numpy as np

def forward(p,m,s,alpha,r):
    u=np.tanh(m@p[:64].reshape(8,8)+p[64:72])
    return (u/r+alpha*s)@p[72:80]+p[80]

def gradient(p,m,s,y,alpha,r):
    u=np.tanh(m@p[:64].reshape(8,8)+p[64:72])
    h=u/r+alpha*s
    e=h@p[72:80]+p[80]-y
    d=(2/len(y))*e
    w=d[:,None]*p[None,72:80]*(1-u*u)/r
    grad=np.concatenate(((m.T@w).ravel(),w.sum(axis=0),h.T@d,np.array([d.sum()])))
    return float(np.mean(e*e)), grad


SEED = None  # An authenticated L1 client replaces this only with one named seed.
SEEDS=(191,193,197,199)
ARCH=("pooled_mlp","causal_conv","causal_attention")
TASKS=("prefix","last","mix","shuffled_mix")
RATES=(0.,.25,1.,2.)
TRAIN, VAL, TEST = slice(0,64),slice(64,96),slice(96,160)

def make_seed(seed):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((160,6,8))
    m0=x.mean(axis=1)
    m1=x[:,-3:].mean(axis=1)
    q=x[:,-1]@(rng.standard_normal((8,8))/np.sqrt(8))
    k=x@(rng.standard_normal((8,8))/np.sqrt(8))
    a=np.einsum("nd,ntd->nt",q,k)/np.sqrt(8)
    a=np.exp(a-a.max(axis=1,keepdims=True)); a/=a.sum(axis=1,keepdims=True)
    m2=np.einsum("nt,ntd->nd",a,x)
    p,l=x[:,:-1,0].mean(axis=1),x[:,-1,0]
    y=[v+rng.normal(0,.1,len(x)) for v in (p,l,.5*(p+l))]
    c=y[-1].copy()
    for sl in (TRAIN,VAL,TEST): c[sl]=rng.permutation(c[sl])
    y.append(c)
    p0=np.concatenate((rng.normal(0,.15,64),np.zeros(8),rng.normal(0,.15,8),[0.]))
    return (m0,m1,m2), x[:,-1], y, p0

def mse(e):
    return float(np.mean(e*e))

def run_seed(seed):
    assert seed in SEEDS
    ms,s,ys,p0=make_seed(seed)
    assert p0.size==81 and all(m.shape==(160,8) for m in ms)
    norms=[max(1e-6,float(np.sqrt(np.mean(np.tanh(m[TRAIN]@p0[:64].reshape(8,8)+p0[64:72])**2))))
           for m in ms]
    output={}
    for name,y in zip(TASKS,ys):
        z=p0[72:].copy()
        for _ in range(40):
            err=s[TRAIN]@z[:8]+z[8]-y[TRAIN]
            z-=.03*(2/64)*np.concatenate((s[TRAIN].T@err,[err.sum()]))
        diagnostic=mse(s[TEST]@z[:8]+z[8]-y[TEST])
        matrix=[]
        for m,r in zip(ms,norms):
            line=[]
            for alpha in RATES:
                p=p0.copy()
                for _ in range(40):
                    _,g=gradient(p,m[TRAIN],s[TRAIN],y[TRAIN],alpha,r)
                    p-=.03*g
                assert np.all(np.isfinite(p))
                errs=[mse(forward(p,m[sl],s[sl],alpha,r)-y[sl]) for sl in (VAL,TEST)]
                assert np.all(np.isfinite(errs))
                line.append(errs)
            matrix.append(line)
        choice=[min(range(len(RATES)),key=lambda i:row[i][0]) for row in matrix]
        # Test outcomes preserved for every candidate; choice uses unrounded validation only.
        output[name]={"selection":choice,"errors":[[[round(v,7) for v in e] for e in line] for line in matrix],
                      "skip_only_test_mse":round(diagnostic,7)}
    return {"seed":seed,"architecture":ARCH,"alphas":RATES,"errors_order":["validation_mse","heldout_mse"],
            "results":output}

if __name__=="__main__":
    if SEED is None:
        import sys
        SEED=int(sys.argv[1])
    print(json.dumps(run_seed(SEED),separators=(",",":")))
