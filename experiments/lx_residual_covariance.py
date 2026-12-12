"""Frozen scalar residual covariance screen; protocol 06600cf75697492d361028d266b07b867940948f."""
import base64
import itertools
import json
import struct
import numpy as np

SEEDS = (101, 103, 107)
GAINS = (.5, 1., 2.)
GRID = (0., .25, .5, 1., 2.)
ARCH = ("pooled_mlp", "causal_attention", "causal_conv")
TASKS = ("prefix", "last", "mix", "shuffled")
TRAIN, VALID, TEST = slice(0, 64), slice(64, 96), slice(96, 128)

def standard(x):
    sd = np.sqrt(np.mean((x[TRAIN] - x[TRAIN].mean()) ** 2))
    assert np.isfinite(sd) and sd > 0
    return (x - x[TRAIN].mean()) / sd

def closed(y, b, s):
    a = np.mean(s*s)
    return float(np.clip(np.mean(s*(y-b))/a, 0., 2.)) if a > 0 else 0.

def mse(y, b, s, alpha, subset):
    return float(np.mean((y[subset]-b[subset]-alpha*s[subset])**2))

assert closed(np.ones(2), np.ones(2), np.zeros(2)) == 0.
assert abs(closed(np.array([.7,-.7]), np.zeros(2), np.array([1.,-1.]))-.7) < 1e-10

rows = []
metrics = []; min_train_margin = float("inf")
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((128, 6, 8))
    mat = lambda: rng.standard_normal((8,8))/np.sqrt(8)
    pooled_mlp = np.tanh(x.mean(axis=1) @ mat()) @ mat()
    q, k = x[:,-1] @ mat(), x @ mat()
    a = np.einsum("nd,ntd->nt", q, k)/np.sqrt(8)
    a = np.exp(a-a.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    causal_attention = np.einsum("nt,ntd->nd", a, x)
    causal_conv = x[:,-3:].mean(axis=1)
    coll = [standard(b[:,0]) for b in (pooled_mlp,causal_attention,causal_conv)]
    raw = (x[:,:-1,0].mean(axis=1), x[:,-1,0])
    s = standard(raw[1])
    targets = [z+rng.normal(0.,.08,128) for z in (*raw, .5*raw[0]+.5*raw[1])]
    shuffled = targets[-1].copy()
    for sub in (TRAIN,VALID,TEST): shuffled[sub] = rng.permutation(shuffled[sub])
    targets.append(shuffled)
    for ti,y0 in enumerate(targets):
        y=standard(y0)
        for g in GAINS:
            branches=[g*b for b in coll]
            coefficients=[closed(y[TRAIN],b[TRAIN],s[TRAIN]) for b in branches]
            for j,b in enumerate(branches):
                alpha=coefficients[j]
                at_grid=min(GRID,key=lambda c:mse(y,b,s,c,VALID))
                m=lambda c:mse(y,b,s,c,TEST)
                gap=min(mse(y,b,s,c,TRAIN) for c in GRID)-mse(y,b,s,alpha,TRAIN)
                assert gap >= -1e-10
                min_train_margin=min(min_train_margin,gap)
                val=(alpha,at_grid,m(alpha),m(at_grid),m(0.),m(1.),
                     *[m(coefficients[i]) for i in range(len(ARCH)) if i != j])
                rows.append(val)
                metrics.append((ti,m(alpha),m(at_grid),m(0.),m(1.)))
bins=[int(round(1000*v)) for row in rows for v in row]
assert len(rows)==108 and min(bins)>=0 and max(bins)<=65535
counts={}
for i,key in enumerate(TASKS):
    pts=[r[1:] for r in metrics if r[0]==i]
    counts[key]=[sum(v[0] < v[j]-1e-10 for v in pts) for j in (1,2,3)]
print(json.dumps(dict(order=["seed","target","gain","architecture"],seeds=SEEDS,
    targets=TASKS,gains=GAINS,architectures=ARCH,
    fields=["closed_alpha","validation_grid_alpha","closed_test_mse","validation_grid_test_mse",
            "fixed_0_test_mse","fixed_1_test_mse","transfer_test_mse_other_1","transfer_test_mse_other_2"],
    format="uint16_be, scale=0.001, other architectures in listed order",
    strict_test_wins_against=["validation_grid","fixed_0","fixed_1"],strict_test_wins=counts,
    min_train_grid_minus_closed=min_train_margin,
    rows_b64=base64.b64encode(struct.pack(">"+str(len(bins))+"H",*bins)).decode()),separators=(",",":")))
