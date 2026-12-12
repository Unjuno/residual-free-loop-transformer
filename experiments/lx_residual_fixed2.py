"""Report held-out fixed alpha=2 and a same-checkpoint gain control."""
import json
import sys

import numpy as np
import lx_residual_scale_shift as shift

FIXED2_SEEDS = (28181, 28211, 28239, 28259, 28271, 28281, 28283, 28299)


def gain_control(p, m, s, r):
    u = np.tanh(m @ p[:64].reshape(8, 8) + p[64:72]) / r
    w = p[72:80]
    h = u + s
    h22 = 2*u + 2*s
    h21 = 2*u + s
    def maxabs(v):
        return float(np.abs(v).max())
    def rms(v):
        return float(np.sqrt(np.mean(v*v)))
    errors = [maxabs(h22/2-h), maxabs((h22 @ w)/2-h @ w), maxabs((h21-h)-u)]
    amplitudes = [rms(u), rms(s), rms(h21-h)]
    if not np.isfinite(errors + amplitudes).all() or max(errors) > 1e-10 or amplitudes[0] <= 1e-8:
        raise ValueError("gain control failed or degenerate")
    return errors + amplitudes


def make_report(seed, allowed):
    if type(seed) is not int or seed not in allowed:
        raise ValueError("seed not in fixed-2 allowlist")
    checks = []
    def audit(p, m, s, r):
        checks.append(gain_control(p, m, s, r))
    row = shift._evaluate(seed, ("mix",), diagnostic=audit)["mix"]
    if len(checks) != 1:
        raise ValueError("expected one frozen alpha-1 checkpoint")
    e = row["errors"]
    ids = [shift.RATES.index(a) for a in (0., 1., 2.)]
    scores = np.stack([e[a, [b, *ids]].T for a, b in enumerate(row["selected"])])
    return dict(seed=seed, arch=shift.ARCH, rates=shift.RATES, shifts=shift.SHIFTS,
                selected=row["selected"], mse_order=["selected","fixed0","fixed1","fixed2"],
                mse=scores.tolist(), identity=e[:, :, 0].tolist(), validation=row["validation"].tolist(),
                skip=row["skip"], base_target_var=row["base_target_var"],
                gain_order=["common_hidden_max_abs","common_centered_max_abs","branch_only_identity_max_abs",
                            "branch_rms","skip_rms","branch_delta_rms"], gain=checks[0])


def run(seed):
    report = json.dumps(make_report(seed, FIXED2_SEEDS), allow_nan=False, separators=(",", ":"))
    if len(report.encode("utf-8")) + 1 > 3500:
        raise ValueError("stdout budget exceeded")
    return report


if __name__ == "__main__":
    print(run(int(sys.argv[1])))
