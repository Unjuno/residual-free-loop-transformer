"""Paired held-out input-scale diagnostic; see docs/experiments/lx-residual-input-scale-shift-20261212.md."""
import json
import sys

import numpy as np
from lx_trainable81_sweep import ARCH, RATES, SEEDS, TEST, TRAIN, VAL, forward, gradient

SHIFTS = ((1., 1.), (.5, 1.), (2., 1.), (1., .5), (1., 2.))
TASKS = ("prefix", "last", "mix")


def mixers(x, wq, wk):
    q, k = x[:, -1] @ wq, x @ wk
    a = np.einsum("nd,ntd->nt", q, k) / np.sqrt(8)
    a = np.exp(a - a.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    return x.mean(axis=1), x[:, -3:].mean(axis=1), np.einsum("nt,ntd->nd", a, x)


def signals(x):
    prefix, last = x[:, :-1, 0].mean(axis=1), x[:, -1, 0]
    return prefix, last, .5 * (prefix + last)


def inputs(seed):
    # Preserve the baseline RNG order, including the shuffled-control draws.
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((160, 6, 8))
    wq, wk = (rng.standard_normal((8, 8)) / np.sqrt(8) for _ in range(2))
    noise = tuple(rng.normal(0, .1, len(x)) for _ in TASKS)
    targets = tuple(f + e for f, e in zip(signals(x), noise))
    dummy = targets[-1].copy()
    for sl in (TRAIN, VAL, TEST):
        dummy[sl] = rng.permutation(dummy[sl])
    p0 = np.concatenate((rng.normal(0, .15, 64), np.zeros(8), rng.normal(0, .15, 8), [0.]))
    return x, wq, wk, targets, noise, p0


def heldout(x, noises, c, l):
    xx = x[TEST].copy()
    xx[:, :-1] *= c
    xx[:, -1] *= l
    return xx, tuple(f + e[TEST] for f, e in zip(signals(xx), noises))


def mse(residual):
    return float(np.mean(residual**2))


def evaluate(seed, tasks=TASKS):
    if seed not in SEEDS:
        raise ValueError("seed not preregistered")
    return _evaluate(seed, tasks)


def _evaluate(seed, tasks, *, diagnostic=None):
    x, wq, wk, targets, noises, p0 = inputs(seed)
    ms, skip = mixers(x, wq, wk), x[:, -1]
    norms = [max(1e-6, float(np.sqrt(np.mean(np.tanh(m[TRAIN] @ p0[:64].reshape(8, 8) +
                        p0[64:72])**2)))) for m in ms]
    regimes = []
    for c, l in SHIFTS:
        xt, yt = heldout(x, noises, c, l)
        regimes.append((mixers(xt, wq, wk), xt[:, -1], yt))
    for i,y in enumerate(targets):
        np.testing.assert_array_equal(regimes[0][2][i], y[TEST])
    out = {}
    for task in tasks:
        i = TASKS.index(task)
        y = targets[i]
        z = p0[72:].copy()
        for _ in range(40):
            err = skip[TRAIN] @ z[:8] + z[8] - y[TRAIN]
            z -= .03 * (2/64) * np.concatenate((skip[TRAIN].T @ err, [err.sum()]))
        error = np.empty((len(ARCH), len(RATES), len(SHIFTS)))
        val = np.empty((len(ARCH), len(RATES)))
        for a,(m,r) in enumerate(zip(ms, norms)):
            for b,alpha in enumerate(RATES):
                p = p0.copy()
                for _ in range(40):
                    _, g = gradient(p, m[TRAIN], skip[TRAIN], y[TRAIN], alpha, r)
                    p -= .03*g
                if not np.all(np.isfinite(p)):
                    raise ValueError("nonfinite fit")
                if diagnostic is not None and task == "mix" and a == 0 and alpha == 1.:
                    diagnostic(p, m[TRAIN], skip[TRAIN], r)
                val[a,b] = mse(forward(p,m[VAL],skip[VAL],alpha,r) - y[VAL])
                for k,(mm,ss,yy) in enumerate(regimes):
                    error[a,b,k] = mse(forward(p,mm[a],ss,alpha,r) - yy[i])
        skip_err = [mse(s @ z[:8] + z[8] - yy[i]) for _,s,yy in regimes]
        v0 = mse(y[TEST] - y[TEST].mean())
        if not (np.isfinite(error).all() and np.isfinite(val).all() and
                np.isfinite(skip_err).all() and np.isfinite(v0) and v0 > 0):
            raise ValueError("nonfinite output or zero unshifted target variance")
        out[task] = dict(selected=val.argmin(axis=1).tolist(), validation=val,
                         errors=error, skip=skip_err, base_target_var=v0)
    return out


def primary_json(seed):
    row = evaluate(seed, ("mix",))["mix"]
    # Each row of mse: [validation-selected, fixed alpha=0, fixed alpha=1].
    scores = np.stack([row["errors"][a, [b, 0, 2]].T for a,b in enumerate(row["selected"])])
    identity = row["errors"][:, :, 0]
    return json.dumps(dict(seed=seed, arch=ARCH, rates=RATES, shifts=SHIFTS, selected=row["selected"],
        mse=scores.tolist(), identity=identity.tolist(), validation=row["validation"].tolist(),
        skip=row["skip"], base_target_var=row["base_target_var"]),
        allow_nan=False,separators=(",",":"))


if __name__ == "__main__":
    print(primary_json(int(sys.argv[1])))
