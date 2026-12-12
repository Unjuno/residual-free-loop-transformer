"""Historical-only wiring for intermediate matched cues."""
import json

import numpy as np
import lx_matched_cues as C
import lx_residual_scale_shift as H
import lx_softsign as S

ANGLES = (np.pi/6, np.pi/3)
RATES = (0., .25, 1., 2.)
NULL_TAG = 0x4D495831


def labels(x, noise):
    p, c = C.targets(x, np.zeros_like(noise))
    return np.stack([np.cos(t)*p + np.sin(t)*c + noise for t in ANGLES])


def null_labels(y, seed):
    out = y.copy()
    permutations = []
    for sid, sl in enumerate(C.SPLITS):
        i = np.arange(len(y))[sl]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, NULL_TAG, sid])))
        j = rng.permutation(i)
        out[i] = y[j]
        permutations.append(j)
    return out, permutations


def policies(row, map_i):
    val, test = row["valid"], row["test"]
    endpoints = min((0,3), key=val.__getitem__)
    full = min(range(4), key=val.__getitem__)
    if row["selected"] != RATES[full]:
        raise ValueError("selection mismatch")
    return dict(valid=val,test=test,ols=row["ols"],choice=[map_i,endpoints,full])


def report(seed, allowlist):
    if type(seed) is not int or seed not in allowlist:
        raise ValueError("unregistered seed")
    if tuple(H.RATES) != RATES:
        raise ValueError("rate grid changed")
    x,_,_,_,noises,p0 = H.inputs(seed)
    y = labels(x,noises[0])
    null,_ = null_labels(y[0],seed)
    a,b,n = C.evaluate(x,p0,np.vstack((y,null)),backend=S)
    nfull = min(range(4),key=n["valid"].__getitem__)
    if n["selected"] != RATES[nfull]:
        raise ValueError("null selection mismatch")
    return dict(seed=seed,angles=["pi/6","pi/3"],rates=RATES,
                policy_order=["nearest","endpoint_validation","full_validation"],
                choice_is_rate_index=True,ols_order=["mean","pool","last","joint"],
                rows=[policies(a,0),policies(b,3)],
                null=dict(angle="pi/6",valid=n["valid"],test=n["test"],mean_ols=n["ols"][0],full=nfull))


def historical_smoke():
    out = json.dumps(report(27239,(27239,)),allow_nan=False,separators=(",",":"))
    if len(out.encode("utf-8"))+1 > 3500:
        raise ValueError("stdout budget exceeded")
    return out
