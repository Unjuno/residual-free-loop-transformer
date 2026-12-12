"""New-seed L1 control, preregistered before execution. Not JRGO.

Same frozen scalar mixers as previous RFLT covariance screen. Every feature
and target is standardized on the 64 training examples only. Four methods
fit on train only: calibrated skip alone, calibrated mixer alone, the old
locked mixer + calibrated skip rule, and the two-coefficient box-constrained
least-squares model (0 <= each coefficient <= 2). The latter nests both
one-feature controls and has an extra degree of freedom. Compare held-out
paired errors by seed, not p-values over architecture rows. No reruns or
changes after seeing outcomes; one L1 job. Split indices 0:64, 64:96 unused,
96:128 held out. Estimate no universality or language-model accuracy.
"""
import json
import numpy as np

SEEDS=(131,149,163,179)
ARCH=("pooled_mlp","causal_attention","causal_conv")
TASKS=("prefix","last","mix","shuffled")
TRAIN=slice(0,64)
TEST=slice(96,128)
METHODS=("skip_only","mixer_only","locked_mixer_plus_skip","joint_box")

def calibrate(z,y):
    a=float(z@z)
    return float(np.clip((z@y)/a,0,2)) if a else 0.

def standard(x):
    q=x[TRAIN]
    sigma=q.std()
    assert sigma>0
    return (x-q.mean())/sigma

def joint(b,s,y):
    # Minimum of a convex quadratic on a box: interior stationary point
    # or one of the four edges (clipped edge minimizers include corners).
    bs=np.column_stack((b,s))
    candidates=[(c,calibrate(s,y-c*b)) for c in (0.,2.)]
    candidates += [(calibrate(b,y-c*s),c) for c in (0.,2.)]
    opt=np.linalg.lstsq(bs,y,rcond=None)[0]
    if np.all((0<=opt)&(opt<=2)):
        candidates.append(tuple(opt))
    return min(candidates,key=lambda u:np.mean((bs@u-y)**2))

assert joint(np.array([1.,0]),np.array([0.,1]),np.array([3.,-.5])) == (2.,0.)
assert np.allclose(joint(np.array([1.,0]),np.array([0.,1]),np.array([.5,1.])),(.5,1.))
out=[]
for seed in SEEDS:
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((128,6,8))
    mat=lambda: rng.standard_normal((8,8))/np.sqrt(8)
    mlp=(np.tanh(x.mean(axis=1)@mat())@mat())[:,0]
    q,k=x[:,-1]@mat(),x@mat()
    a=np.einsum("nd,ntd->nt",q,k)/np.sqrt(8)
    a=np.exp(a-a.max(axis=1,keepdims=True))
    a/=a.sum(axis=1,keepdims=True)
    attn=np.einsum("nt,ntd->nd",a,x)[:,0]
    conv=x[:,-3:,0].mean(axis=1)
    p,l=x[:,:-1,0].mean(axis=1),x[:,-1,0]
    s=standard(l)
    targets=[z+rng.normal(0.,.08,128) for z in (p,l,.5*p+.5*l)]
    shuffled=targets[-1].copy()
    for sub in (TRAIN,slice(64,96),TEST):
        shuffled[sub]=rng.permutation(shuffled[sub])
    for y0 in (*targets,shuffled):
        y=standard(y0)
        for b0 in (mlp,attn,conv):
            b=standard(b0)
            sb=calibrate(s[TRAIN],y[TRAIN])
            bm=calibrate(b[TRAIN],y[TRAIN])
            lk=calibrate(s[TRAIN],(y-b)[TRAIN])
            g,k=joint(b[TRAIN],s[TRAIN],y[TRAIN])
            preds=(sb*s,bm*b,b+lk*s,g*b+k*s)
            tr=[np.mean((w[TRAIN]-y[TRAIN])**2) for w in preds]
            assert tr[3]<=min(tr[:3])+1e-10
            vals=[round(float(np.mean((w[TEST]-y[TEST])**2)),5) for w in preds]
            out.append(vals+[round(float(g),5),round(float(k),5)])
assert len(out)==48
print(json.dumps({"layout":[SEEDS,TASKS,ARCH],"columns":[*METHODS,"joint_mixer","joint_skip"],"test_mse_rows":out,"train_nesting_checked":True},separators=(",",":")))
