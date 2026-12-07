"""Meaningful invariance and surrogate-adjoint contract checks, not gradcheck."""
import copy
import math
import numpy as np
import torch
from torch.nn import functional as F
import pilot
import transport as t


def flat_grad(m):
    return torch.cat([p.grad.detach().flatten() for p in m.parameters()])


def main():
    pilot.worker()
    torch.manual_seed(2026121208)
    b = pilot.sample(np.random.default_rng(2026121209), 16, 'addition')
    old = pilot.Model('A', False, 'native')
    state = copy.deepcopy(old.state_dict())
    old_z = old(b)
    F.cross_entropy(old_z, b[-1]).backward()
    exact = flat_grad(old)
    details = []
    for method in t.METHODS:
        m = t.Model(method)
        m.load_state_dict(state)
        if method == 'native':
            m.force_native_wrapper = True
        z = m(b)
        if method != 'residual':
            assert torch.equal(z, old_z), method
        with torch.no_grad():
            assert torch.equal(z, m(b)), method
        F.cross_entropy(z, b[-1]).backward()
        if method in ('native', 'lr2'):
            assert torch.equal(exact, flat_grad(m)), method
        details.append(dict(method=method, params=sum(p.numel() for p in m.parameters()),
                            logits_match_plain=bool(torch.equal(z, old_z)),
                            exact_param_grad_match=bool(torch.equal(exact, flat_grad(m)))))
        assert sum(p.numel() for p in m.parameters()) == 51424
    # Native-wrapper equivalence includes one complete, clipped AdamW update.
    wrapped = t.Model('native')
    wrapped.load_state_dict(state)
    wrapped.force_native_wrapper = True
    F.cross_entropy(wrapped(b), b[-1]).backward()
    for m in (old, wrapped):
        o = t.optimizer(m)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        o.step()
    assert all(torch.equal(a, b) for a, b in zip(old.parameters(), wrapped.parameters()))

    # Tiny exact local VJP identity and raw added bypass with unchanged weight VJP.
    torch.manual_seed(2026121210)
    local = []
    for method in ('native', 'raw_all'):
        x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
        w = torch.randn(5, 5, dtype=torch.float64, requires_grad=True)
        g = torch.randn(2, 3, 5, dtype=torch.float64)
        xx, ww = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
        (xx @ ww).backward(g)
        a, bypass = t.Fork.apply(x, method, None, 1)
        y = t.Attach.apply(a @ w, bypass)
        assert torch.equal(y, xx @ ww)
        y.backward(g)
        expected = xx.grad if method == 'native' else xx.grad + t.RHO * g
        assert torch.equal(x.grad, expected)
        assert torch.equal(w.grad, ww.grad)
        local.append(dict(method=method, exact_expected_vjp=True, unchanged_weight_vjp=True))

    # Random, exact-zero, parallel, antiparallel, and near-parallel stress cases.
    bounds = []
    for dtype in (torch.float32, torch.float64):
        a = torch.randn(32, 17, 32, dtype=dtype)
        b = torch.randn_like(a)
        a[0] = 0
        b[1] = 0
        a[2] = 0
        b[2] = 0
        b[3] = a[3]
        b[4] = -a[4]
        b[5] = a[5] + 1e-9 * b[5]
        for method in t.METHODS:
            h = t.combine(a, b, method)
            assert torch.isfinite(h).all(), (dtype, method)
            query = method.endswith('_query')
            aa, bb, hh = (a[:, -1:], b[:, -1:], h[:, -1:]) if query else (a, b, h)
            if query:
                assert torch.equal(h[:, :-1], a[:, :-1]), method
            budget = torch.maximum(t.norm(aa), t.FLOOR * t.norm(bb)) if 'floor' in method else t.norm(aa)
            if method in t.CANDIDATES:
                assert torch.all(t.norm(hh) <= budget * (1 + 3e-6) + 1e-12), method
                if method.startswith('ortho'):
                    cos = (t.unit(aa) * t.unit(hh)).sum(-1)
                    assert cos.min() >= -3e-6, (method, cos.min())
                    assert torch.allclose(hh[3:6], aa[3:6], rtol=3e-6, atol=1e-6), method
            if method == 'raw_gain_all':
                valid = t.norm(aa) > t.EPS
                assert torch.allclose(t.norm(hh)[valid], t.norm(aa + t.RHO * bb)[valid], rtol=3e-6, atol=1e-6)
            if method == 'ortho_floor_query':
                assert t.norm(hh[0]).min() > 0, 'Floor must rescue zero a with nonzero b'
            if method == 'floor_gain_query':
                assert torch.count_nonzero(hh[0]) == 0, 'Gain-only cannot create a direction'
            bounds.append(dict(dtype=str(dtype), method=method, finite=True, bounds_checked=True))

    # Local positive angle is not parameter-space descent: explicit counterexample.
    a = torch.tensor([1., 0.], dtype=torch.float64)
    h = torch.tensor([1., 2.], dtype=torch.float64)
    A = torch.tensor([[1., 0.], [-1., 1.]], dtype=torch.float64)
    assert a @ h > 0 and (A.T @ a) @ (A.T @ h) < 0
    t.write_json('preflight.json', dict(status='PASS', invariance=details, local_vjp=local,
                                       numerical_bounds=bounds, native_optimizer_update_equal=True,
                                       optimizer_step_calls=2, local_descent_counterexample=True,
                                       source_hashes=t.sources(), test_data_generated=False,
                                       note='Non-native rules are deliberate surrogate adjoints; exact gradcheck is inapplicable.'))
    print('PASS: forward invariance, native exact VJP/update, bypass contract, zeros/projection/budget; 2 optimizer steps.')


if __name__ == '__main__':
    main()
