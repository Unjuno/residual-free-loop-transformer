"""Pre-sweep L1 smoke for protocol c4c1bae; no main comparison is run here."""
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

def smoke():
    rng=np.random.default_rng(191)
    x=rng.standard_normal((160,6,8))
    m0=x.mean(axis=1)
    m1=x[:,-3:].mean(axis=1)
    q=x[:,-1]@(rng.standard_normal((8,8))/np.sqrt(8))
    k=x@(rng.standard_normal((8,8))/np.sqrt(8))
    a=np.einsum("nd,ntd->nt",q,k)/np.sqrt(8)
    a=np.exp(a-a.max(axis=1,keepdims=True))
    a/=a.sum(axis=1,keepdims=True)
    m2=np.einsum("nt,ntd->nd",a,x)
    y=.5*(x[:,:-1,0].mean(axis=1)+x[:,-1,0])+rng.normal(0,.1,len(x))
    p0=np.concatenate((rng.normal(0,.15,64),np.zeros(8),rng.normal(0,.15,8),[0.]))
    s=x[:,-1]
    assert len(p0)==81
    ans={}
    for name,m in zip(("pooled_mlp","causal_conv","causal_attention"),(m0,m1,m2)):
        p=p0.copy()
        r=max(1e-6,float(np.sqrt(np.mean(np.tanh(m[:64]@p[:64].reshape(8,8)+p[64:72])**2))))
        tr=(m[:64],s[:64],y[:64],1.,r)
        first=gradient(p,*tr)[0]
        for _ in range(40):
            _,g=gradient(p,*tr)
            assert np.all(np.isfinite(g))
            p-=.03*g
        final=gradient(p,*tr)[0]
        assert np.isfinite(final) and final<first
        # Smoke only: test and validation errors are deliberately not emitted.
        ans[name]={"train_start":first,"train_end":final}
    return ans
def job_tests():
    m=np.arange(48,dtype=float).reshape(6,8)/32-.6
    s=m[:,::-1].copy()
    p=np.arange(81,dtype=float)/100-.4
    y=np.linspace(-1,1,6)
    for alpha in (0.,1.):
        loss,g=gradient(p,m,s,y,alpha,1.25)
        assert len(g)==81
        finite=np.asarray([(gradient(p+dv,m,s,y,alpha,1.25)[0]-
                         gradient(p-dv,m,s,y,alpha,1.25)[0])/(2e-5)
                         for dv in np.eye(81)*1e-5])
        assert np.max(np.abs(g-finite))<1e-6,"analytic gradient differs from finite differences"
    assert np.array_equal(forward(p,m,s,0.,1.25),forward(p,m,s+1000,0.,1.25))
    assert np.allclose(forward(p,m,s+1,1.,1.25)-forward(p,m,s,1.,1.25),p[72:80].sum())
    return True

if __name__=="__main__":
    assert job_tests()
    q=smoke()
    assert q==smoke()
    print(json.dumps({"gradient_full_vector":True,"alpha_zero_checks":True,"deterministic_repeat":True,"trainable_scalars":81,"smoke_seed":191,"training_only":q},separators=(",",":")))
