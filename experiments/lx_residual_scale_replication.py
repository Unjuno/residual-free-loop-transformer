"""Run only preregistered independent seeds with the immutable shift algorithm."""
import sys
from types import FunctionType

import numpy as np
import lx_residual_scale_shift as shift

REPLICATION_SEEDS = (27181,27211,27239,27259,27271,27281,27283,27299)


def build_runner(allowed):
    # Specialize only the allowlist without mutating the original module.
    namespace = dict(shift.evaluate.__globals__, SEEDS=tuple(allowed))
    f = shift.evaluate
    namespace["evaluate"] = FunctionType(f.__code__, namespace, f.__name__,
                                         f.__defaults__, f.__closure__)
    g = shift.primary_json
    return FunctionType(g.__code__, namespace, g.__name__, g.__defaults__, g.__closure__)


def same_model_contrast(seed):
    # Fit one fixed-alpha=1 MLP and measure it twice on two paired regimes.
    x,wq,wk,ys,noise,p = shift.inputs(seed)
    m = shift.mixers(x,wq,wk)[0]
    t = shift.TRAIN
    r = max(1e-6,float(np.sqrt(np.mean(np.tanh(m[t] @ p[:64].reshape(8,8) +
                     p[64:72])**2))))
    for _ in range(40):
        _,g = shift.gradient(p,m[t],x[t,-1],ys[2][t],1.,r)
        p -= .03*g
    if not np.isfinite(p).all():
        raise ValueError("nonfinite negative-control fit")
    values = []
    for c in (1.,2.):
        xt,y = shift.heldout(x,noise,c,1.)
        a = shift.mixers(xt,wq,wk)[0]
        y0 = shift.forward(p,a,xt[:,-1],1.,r)
        y1 = shift.forward(p.copy(),a.copy(),xt[:,-1].copy(),1.,r)
        values.append(shift.mse(y0-y[2])-shift.mse(y1-y[2]))
    return tuple(values)


def replicate(seed):
    if type(seed) is not int or seed not in REPLICATION_SEEDS:
        raise ValueError("seed not in the preregistered replication")
    if same_model_contrast(seed) != (0.,0.):
        raise ValueError("nonzero or nonfinite same-model contrast")
    result = build_runner(REPLICATION_SEEDS)(seed)
    if len(result.encode("utf-8"))+1 > 3500:
        raise ValueError("replication receipt exceeds the output budget")
    return result


if __name__ == "__main__":
    print(replicate(int(sys.argv[1])))
