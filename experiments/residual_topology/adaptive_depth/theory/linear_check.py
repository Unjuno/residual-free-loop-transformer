"""Independent finite-series, cache, fallback and nonnormal-counterexample check.

No model training. NumPy FP64; exact arithmetic identities checked numerically.
All arrays, coefficients and norms are dimensionless.
"""
import json
from pathlib import Path
import numpy as np


def serial(A, q):
    """A[i] is transposed input Jacobian of residual branch i."""
    a = np.tile(q, (len(A) + 1, 1))
    for j in range(len(A) - 1, -1, -1):
        a[j] = a[j + 1] + A[j] @ a[j + 1]
    return a


def rounds(A, q, count, cached):
    L = len(A)
    a = np.tile(q, (L + 1, 1))
    v = [None] * L
    rows = []
    calls = 0
    for k in range(1, count + 1):
        old = a.copy()
        for j in range(L - k + 1 if cached else L):
            v[j] = A[j] @ old[j + 1]
            calls += 1
        a[-1] = q
        for j in range(L - 1, -1, -1):
            a[j] = a[j + 1] + v[j]
        ratio_all = float(np.linalg.norm(a - old) / max(np.linalg.norm(a), 1e-30))
        ratio_hidden = float(np.linalg.norm((a - old)[:-1]) / max(np.linalg.norm(a[:-1]), 1e-30))
        rows.append({"round": k, "ratio": ratio_all,
                     "ratio_all_boundaries": ratio_all,
                     "ratio_hidden_only": ratio_hidden,
                     "input_vjp_calls": calls})
    return a, rows


def main():
    seed = 2026122901
    rng = np.random.default_rng(seed)
    rows = []
    for L in (1, 2, 3, 8):
        for scale in (0.1, 1.0, 3.0):
            A = rng.normal(size=(L, 5, 5)) * scale
            q = rng.normal(size=5)
            exact = serial(A, q)
            T = np.zeros(((L + 1) * 5, (L + 1) * 5))
            for i in range(L):
                for j in range(i + 1, L + 1):
                    T[i*5:(i+1)*5, j*5:(j+1)*5] = A[j - 1]
            b = np.tile(q, L + 1)
            series = b.copy()
            term = b.copy()
            for k in range(L + 1):
                if k:
                    term = T @ term
                    series += term
                cached, cc = rounds(A, q, k, True)
                uncached, _ = rounds(A, q, k, False)
                assert np.array_equal(cached, uncached)
                np.testing.assert_allclose(cached.ravel(), series, atol=1e-9, rtol=1e-12)
                np.testing.assert_allclose(cached[L-k:], exact[L-k:], atol=1e-9, rtol=1e-12)
                fallback = cached.copy()
                for j in range(L - k - 1, -1, -1):
                    fallback[j] = fallback[j + 1] + A[j] @ fallback[j + 1]
                np.testing.assert_allclose(fallback, exact, atol=1e-9, rtol=1e-12)
                error = exact - cached
                residual = (b + T @ cached.ravel() - cached.ravel()).reshape(L + 1, 5)
                beta = [float(np.linalg.norm(a, 2)) for a in A]
                bound = np.zeros(L + 1)
                for j in range(L - 1, -1, -1):
                    bound[j] = np.linalg.norm(residual[j]) + sum(beta[t] * bound[t + 1] for t in range(j, L))
                # These are numerical checks of real-arithmetic identities, not an FP interval proof.
                assert np.all(np.linalg.norm(error, axis=1) <= bound + 1e-8)
                assert (cc[-1]["input_vjp_calls"] if cc else 0) == k*(2*L-k+1)//2
                rows.append({"layers": L, "scale": scale, "round": k,
                             "cached_equal_uncached": True,
                             "max_fallback_abs_error": float(np.max(np.abs(fallback-exact))),
                             "input_vjp_calls": k*(2*L-k+1)//2})
    E = np.eye(3)
    eps, M = 1e-6, 1e8
    A = np.array([M*np.outer(E[:, 2], E[:, 2]), np.outer(E[:, 2], E[:, 1]),
                  eps*np.outer(E[:, 1], E[:, 0])])
    ap, counter_rows = rounds(A, E[:, 0], 2, True)
    _, exact_depth_rows = rounds(A, E[:, 0], 3, True)
    exact = serial(A, E[:, 0])
    assert counter_rows[-1]["ratio"] < 1e-6
    assert counter_rows[-1]["ratio_hidden_only"] < 1e-6
    np.testing.assert_allclose(counter_rows[0]["ratio_hidden_only"], eps/np.sqrt(1+eps**2), rtol=1e-14, atol=0.)
    np.testing.assert_allclose(counter_rows[1]["ratio_hidden_only"], np.sqrt(2)*eps/np.sqrt(3+5*eps**2), rtol=1e-14, atol=0.)
    err = float(np.linalg.norm(exact[0]-ap[0])/np.linalg.norm(exact[0]))
    assert err > .999
    out = {"purpose": "independent theory identity checks; no training", "numpy": np.__version__,
           "dtype": "float64", "seed": seed, "passed_cases": len(rows), "cases": rows,
           "diagnostic_revision": 2,
           "previous_result": "linear_check_v1.json",
           "change": "Preserve original all-boundary ratios and add the main experiment's terminal-excluded hidden-only ratios; no training source change.",
           "counterexample": {"epsilon": eps, "M": M, "rounds": counter_rows,
                              "exact_depth_rounds": exact_depth_rows,
                              "ratio_definitions": {
                                  "ratio": "Legacy alias of ratio_all_boundaries, includes terminal adjoint q in the denominator.",
                                  "ratio_all_boundaries": "norm(a_k-a_(k-1))/max(norm(a_k),1e-30), boundaries 0..L.",
                                  "ratio_hidden_only": "norm((a_k-a_(k-1))[:-1])/max(norm(a_k[:-1]),1e-30), boundaries 0..L-1; matches the main training predicate."},
                              "main_predicate_hidden_ratio_round2": counter_rows[1]["ratio_hidden_only"],
                              "approx_input_adjoint": ap[0].tolist(),
                              "true_input_adjoint": exact[0].tolist(),
                              "relative_input_adjoint_error": err}}
    path = Path(__file__).with_name("linear_check.json")
    path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"passed_cases": len(rows), "counterexample_relative_input_adjoint_error": err,
                      "hidden_ratios": [r["ratio_hidden_only"] for r in exact_depth_rows],
                      "output": str(path)}))


if __name__ == "__main__":
    main()
