"""Pre-registered L1 synthetic check; not JRGO or an end-to-end result."""
import json
import numpy as np

SEEDS = (17, 29)
RATES = (1., 0., .25, .5, 2.)  # first candidate wins exact validation ties
LAM = .1
TRAIN, VAL, TOTAL = 48, 72, 96

def evaluate(seed):
    rng = np.random.default_rng(seed)
    n, t, d = TOTAL, 6, 8
    x = rng.normal(size=(n, t, d))
    skip = x[:, -1]
    def mat():
        return rng.normal(size=(d, d)) / np.sqrt(d)
    # Both branches see the full input; the MLP pools it uniformly.
    mlp = np.tanh(x.mean(axis=1) @ mat()) @ mat()
    q, k, v = skip @ mat(), x @ mat(), x @ mat()
    a = np.einsum("nd,ntd->nt", q, k) / np.sqrt(d)
    a = np.exp(a - a.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    attention = np.einsum("nt,ntd->nd", a, v) @ mat()
    branches = (mlp, attention)
    w = rng.normal(size=d) / np.sqrt(d)
    noise = rng.normal(0, .08, n)
    prefix = x[:, :-1, 0].mean(axis=1) + noise
    shuffled = prefix.copy()
    for lo, hi in ((0, TRAIN), (TRAIN, VAL), (VAL, TOTAL)):
        shuffled[lo:hi] = shuffled[lo:hi][rng.permutation(hi - lo)]
    targets = (prefix, skip @ w + noise, shuffled)
    def head(f, y, gain, coefficient):
        h = gain * f + coefficient * skip
        h = (h - h[:TRAIN].mean(axis=0)) / np.maximum(h[:TRAIN].std(axis=0), 1e-12)
        tr = h[:TRAIN]
        mu = y[:TRAIN].mean()
        b = np.linalg.solve(tr.T @ tr / TRAIN + LAM * np.eye(d),
                            tr.T @ (y[:TRAIN] - mu) / TRAIN)
        return mu + h @ b
    out = {}
    for name, y in zip(("prefix", "skip_control", "shuffle_control"), targets):
        def score(p, lo, hi):
            return float(np.mean((p[lo:hi] - y[lo:hi]) ** 2) / np.var(y[:TRAIN]))
        predictions = []
        inv = []
        for f in branches:
            # Training-only branch scale puts the two mixers in the same units.
            f = f / np.sqrt(np.mean(f[:TRAIN] ** 2))
            predictions.append([head(f, y, 1., c) for c in RATES])
            # Same effective ratio alpha/g; pure branch-only change at fixed
            # nominal coefficient is equivalent to a different relative rate.
            inv.append(float(np.max(np.abs(head(f, y, 2., 1.) - predictions[-1][3]))))
        assert max(inv) < 1e-10
        pick = [min(range(len(RATES)), key=lambda i: score(p[i], TRAIN, VAL))
                for p in predictions]
        for j, arch in enumerate(("mlp", "attention")):
            errors = [score(p, VAL, TOTAL) for p in predictions[j]]
            out[name + "/" + arch] = [RATES[pick[j]], RATES[pick[1-j]],
                *[round(errors[i], 7) for i in (1,0,pick[j],pick[1-j])], inv[j]]
    return out

print(json.dumps({"columns":["selected_rate","transfer_rate","fixed_0_nmse","fixed_1_nmse","selected_nmse","transfer_nmse","equal_ratio_max_delta"],"seeds":{s:evaluate(s) for s in SEEDS}},separators=(",",":"),sort_keys=True))
