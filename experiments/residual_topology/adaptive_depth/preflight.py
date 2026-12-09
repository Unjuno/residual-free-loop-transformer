"""Numerical and state-isolation gates, no retained main training updates."""
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import pilot
import train_feedback as tf
import residual_feedback as rf
import adaptive as ad
import experiment as exp


def main():
    pilot.worker()
    assert not Path('preflight.json').exists()
    result = dict(passed=False, cases=[], optimizer_updates=0,
                  sources={f: exp.sha(f) for f in exp.SOURCES},
                  scope='Numerical correctness only; no validation selection or retained training.')
    start = time.perf_counter()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            for task in pilot.TASKS:
                for state in ('initial', 'prior_final'):
                    seed = 2026122590 if task == 'memory' else 2026122591
                    m, n, ps, gr = tf.setup(seed)
                    checkpoint = None
                    if state == 'prior_final':
                        checkpoint = Path('../path_prior/runs') / f'{task}_2026122400_bp.pt'
                        m.load_state_dict(torch.load(checkpoint, weights_only=True))
                    before = pilot.digest(ps)
                    b = pilot.sample(np.random.default_rng(2026122592), 16, task)
                    z, loss, reference, _ = ad.gradient(m, b, ps, gr, 'bp')
                    rows = []
                    for k in range(9):
                        zz, ll, gs, stats = ad.gradient(m, b, ps, gr, f'k{k}')
                        oldz, oldloss, oldgs, _ = rf.local(m, b, ps, gr, k)
                        assert torch.equal(z, zz) and torch.equal(z, oldz)
                        exact_cache = all(torch.equal(g, r) for g, r in zip(gs, oldgs))
                        assert exact_cache
                        assert stats['input_vjps'] == k * (17 - k) // 2
                        error = ad.error_metrics(gs, reference, gr)
                        if k == 8:
                            assert error['relative_error'] <= 2e-5
                        rows.append(dict(cache_equal=True, **stats, error=error))
                    for mode in ('local_exact', 'adapt_010', 'adapt_003', 'hybrid_010'):
                        zz, ll, gs, stats = ad.gradient(m, b, ps, gr, mode)
                        assert torch.equal(z, zz)
                        error = ad.error_metrics(gs, reference, gr)
                        if stats['stop'] in ('local_exact', 'exact_depth', 'exact_prefix_fallback'):
                            assert error['relative_error'] <= 2e-5
                        rows.append(dict(**stats, error=error))
                    zz, ll, gs, stats = ad.gradient(m, b, ps, gr, 'hybrid_010', force_fallback=True)
                    error = ad.error_metrics(gs, reference, gr)
                    assert stats['stop'] == 'exact_prefix_fallback' and stats['rounds'] == 4
                    assert stats['input_vjps'] == 30 and stats['prefix_vjps'] == 4
                    assert error['relative_error'] <= 2e-5 and torch.equal(z, zz)
                    assert before == pilot.digest(ps)
                    result['cases'].append(dict(task=task, state=state, init=before, batch_sha=pilot.digest(b),
                       checkpoint=str(checkpoint) if checkpoint else None,
                       checkpoint_sha256=exp.sha(checkpoint) if checkpoint else None, rows=rows,
                       forced_fallback_error=error, weights_unchanged=True))
            # A diagnostic exact gradient must not modify decisions/AdamW state.
            result['purity'] = []
            for mode in ('bp', 'k2', 'adapt_003', 'hybrid_010'):
                m, n, ps, gr = tf.setup(2026122593)
                other, _, qs, qgr = tf.setup(2026122593)
                opt = torch.optim.AdamW(ps, lr=.001, weight_decay=.01, foreach=False)
                qopt = torch.optim.AdamW(qs, lr=.001, weight_decay=.01, foreach=False)
                b = pilot.sample(np.random.default_rng(2026122594), 16, 'addition')
                a, _, _, _ = exp.train_step(m, b, ps, gr, opt, mode, 1, diagnose=False)
                c, _, _, _ = exp.train_step(other, b, qs, qgr, qopt, mode, 1, diagnose=True)
                result['optimizer_updates'] += 2
                assert a == c
                assert all(torch.equal(p, q) for p, q in zip(ps, qs))
                assert all(torch.equal(opt.state[p][key], qopt.state[q][key]) for p, q in zip(ps, qs) for key in opt.state[p])
                result['purity'].append(dict(mode=mode, exact_weights_optimizer=True))
        result['passed'] = True
    except Exception:
        result['failure'] = traceback.format_exc()
        raise
    finally:
        result['wall_seconds'] = time.perf_counter() - start
        Path('preflight.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k not in ('cases', 'sources')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
