"""Matched pool/skip synthetic cues; no fresh seeds are registered here."""
import json

import numpy as np
import lx_residual_scale_shift as H

SPLITS = (H.TRAIN, H.VAL, H.TEST)


def targets(x, noise):
    p = x[:, :-1, 0].mean(axis=1)
    l = x[:, -1, 0]
    m = x[:, :, 0].mean(axis=1)
    return np.stack((np.sqrt(6)*m, (p-l)/np.sqrt(6/5))) + noise


def fit_one(m, s, y, p0, r, alpha, *, backend=H):
    p = p0.copy()
    tr = H.TRAIN
    for _ in range(40):
        _, g = backend.gradient(p, m[tr], s[tr], y[tr], alpha, r)
        p -= .03*g
    if not np.isfinite(p).all():
        raise ValueError("nonfinite fitted model")
    return p


def ols_scores(m, s, y):
    tr, _, te = SPLITS
    cols = (np.ones(len(y)), m[:, 0], s[:, 0])
    out = []
    for inds in ((0,), (0,1), (0,2), (0,1,2)):
        a = np.column_stack([cols[i] for i in inds])
        w, _, rank, _ = np.linalg.lstsq(a[tr],y[tr],rcond=None)
        if rank != len(inds):
            raise ValueError("rank-deficient baseline")
        out.append(H.mse(a[te]@w-y[te]))
    return out


def evaluate(x, p0, y, *, backend=H):
    tr, va, te = SPLITS
    m, s = x.mean(axis=1), x[:,-1]
    phi = np.tanh if backend is H else backend.phi
    r = max(1e-6,float(np.sqrt(np.mean(phi(m[tr]@p0[:64].reshape(8,8)+p0[64:72])**2))))
    rows = []
    for yy in y:
        ps = [fit_one(m,s,yy,p0,r,a,backend=backend) for a in H.RATES]
        val = [H.mse(backend.forward(p,m[va],s[va],a,r)-yy[va]) for p,a in zip(ps,H.RATES)]
        selected = int(np.argmin(val))
        test = [H.mse(backend.forward(p,m[te],s[te],a,r)-yy[te]) for p,a in zip(ps,H.RATES)]
        ols = ols_scores(m,s,yy)
        if not np.isfinite(val+test+ols).all():
            raise ValueError("nonfinite evaluation")
        rows.append(dict(selected=H.RATES[selected],valid=val,test=test,ols=ols,params=ps,norm=r))
    return rows


def report(seed, allowlist, *, backend=H):
    if type(seed) is not int or seed not in allowlist:
        raise ValueError("unregistered seed")
    x,_,_,_,noises,p0 = H.inputs(seed)
    noise = noises[0]
    te = H.TEST
    m, s = x.mean(axis=1), x[:,-1]
    y = targets(x,noise)
    cf = x[te].copy()
    delta = .5
    cf[:,:-1,0] -= delta/5
    cf[:,-1,0] += delta
    mc, sc = cf.mean(axis=1), cf[:,-1]
    yc = targets(cf,noise[te])
    def maxerr(v):
        return float(np.max(np.abs(v)))
    checks = [maxerr(mc-m[te]),maxerr(yc[0]-y[0,te]),maxerr(yc[1]-y[1,te]+6*delta/(5*np.sqrt(6/5)))]
    rows = evaluate(x,p0,y,backend=backend)
    for row in rows:
        pz = row.pop("params")[H.RATES.index(0.)]
        r = row.pop("norm")
        checks.append(maxerr(backend.forward(pz,mc,sc,0.,r)-backend.forward(pz,m[te],s[te],0.,r)))
    if not np.isfinite(checks).all() or max(checks)>1e-10:
        raise ValueError("counterfactual mismatch")
    return dict(seed=seed,rates=H.RATES,task_order=["pool","contrast"],ols_order=["mean","pool","last","joint"],checks=checks,rows=rows)


def historical_smoke():
    out = json.dumps(report(27239,(27239,)),allow_nan=False,separators=(",",":"))
    if len(out.encode("utf-8"))+1>3500:
        raise ValueError("stdout budget exceeded")
    return out
