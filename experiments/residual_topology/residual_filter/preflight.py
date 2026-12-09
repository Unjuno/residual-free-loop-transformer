"""Meaningful endpoint, analytic-adjoint, filter and update invariants."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def main():
    e.pilot.worker()
    rows = []
    with sdpa_kernel(SDPBackend.MATH):
        for seed in (2026122790, 2026122791):
            base, ps, opt, rng = e.make(seed, 'bp_lr100')
            b = e.pilot.sample(rng, 16, 'addition')
            z, loss, bp, _ = e.ad.gradient(base.core, b, ps, e.tf.groups(base.core)[2], 'bp')
            _, _, k0, _ = e.ad.gradient(base.core, b, ps, e.tf.groups(base.core)[2], 'k0')
            for gamma, reference in ((0., k0), (1., bp)):
                c = dict(e.CONFIGS['gain000_all'], gain=gamma)
                m = e.SearchModel(seed, c)
                zz = m(b)
                gg = torch.autograd.grad(F.cross_entropy(zz, b[-1]), tuple(m.parameters()))
                err = e.ad.error_metrics(gg, reference, e.tf.groups(m.core)[2])['relative_error']
                assert torch.equal(z, zz) and err < 2e-6
                rows.append(dict(seed=seed, endpoint=gamma, gradient_relative_error=err))
            for name, config in e.CONFIGS.items():
                m = e.SearchModel(seed, config)
                assert m.base_initial == base.base_initial
                if config['family'] in ('backward', 'baseline', 'reference'):
                    for t in (1, 301, 1800):
                        m.t = t
                        assert torch.equal(m(b), z), (name, t)
                if config['kind'] in ('half', 'rms_half'):
                    assert torch.equal(m.half_masks.sum(-1), torch.full((8,), 16.))
            # One full AdamW update equality at gamma1, including moments/counter.
            same = e.SearchModel(seed, dict(e.CONFIGS['gain000_all'], gain=1.))
            qp = tuple(same.parameters())
            qo = torch.optim.AdamW(qp, lr=.001, weight_decay=.01, foreach=False)
            e.train_step(base, ps, opt, b, 1)
            e.train_step(same, qp, qo, b, 1)
            assert all(torch.equal(a, q) for a, q in zip(ps, qp))
            assert all(torch.equal(opt.state[a][k], qo.state[q][k]) for a, q in zip(ps, qp) for k in opt.state[a])
            rows.append(dict(seed=seed, optimizer_endpoint_equal=True))
        analytic = []
        for gamma in (0., .5, 1., 1.5):
            x = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
            a = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
            b = torch.tensor(-.4, dtype=torch.float64, requires_grad=True)
            h = x + a * e.InputGain.apply(x, gamma)
            y = h + b * e.InputGain.apply(h, gamma)
            gx, ga, gb = torch.autograd.grad(y.square()/2, (x, a, b))
            q = y.detach()
            expect = ((1+gamma*a.detach())*(1+gamma*b.detach())*q,
                      x.detach()*(1+gamma*b.detach())*q, h.detach()*q)
            error = max(float(abs(g-r)) for g, r in zip((gx, ga, gb), expect))
            assert error < 1e-12
            analytic.append(dict(gamma=gamma, max_absolute_error=error))
        s = torch.tensor([[1., 0.]], dtype=torch.float64)
        b = torch.tensor([[-2., 3.]], dtype=torch.float64)
        assert torch.equal(e.filtered_branch(s,b,'conflict'), torch.tensor([[0.,3.]],dtype=torch.float64))
        assert abs(float(e.filtered_branch(s,b,'cap').norm())-1.) < 1e-12
        for kind in ('conflict', 'cap'):
            assert torch.isfinite(e.filtered_branch(torch.zeros_like(s), torch.zeros_like(b), kind)).all()
        s = torch.ones(2,3,32)
        b = torch.arange(32.).expand(2,3,32)
        filtered = e.filtered_branch(s,b,'align_half')
        assert torch.equal(filtered[...,:16], torch.zeros(2,3,16))
        assert torch.equal(filtered[...,16:], b[...,16:])
        # Counterexample: removing conflict may reverse the true descent direction.
        x = torch.tensor(-1., requires_grad=True)
        skip, branch = e.FilterFork.apply(x.reshape(1,1), 'conflict', None, 0)
        y = skip - 2*branch
        g = torch.autograd.grad(y.square().sum()/2, x)[0]
        assert float(g) == 1. and (-1. - .1*float(g))**2/2 > .5
        # Global controller starts at1; the measured step only affects the next step.
        m, ps, opt, rng = e.make(2026122792, 'global_all')
        batch = e.pilot.sample(rng,16,'addition')
        before = m.gains.copy()
        F.cross_entropy(m(batch),batch[-1]).backward()
        assert np.array_equal(before,m.gains) and all(v is not None for v in m.observed)
        m.controller_update()
        assert np.isfinite(m.gains).all() and (m.gains>=.5).all() and (m.gains<=1.5).all()
        # Zero forward gate initially blocks branch parameter gradients, not its own.
        m,ps,opt,rng = e.make(2026122793,'learned_scalar000')
        batch = e.pilot.sample(rng,16,'addition')
        F.cross_entropy(m(batch),batch[-1]).backward()
        assert any(float(g) != 0 for g in m.residual_gate.grad)
        assert all(p.grad is not None and not torch.count_nonzero(p.grad) for op in m.core.ops for p in op.parameters())
    e.dump(e.ROOT/'preflight.json',dict(passed=True,endpoint_checks=rows,
        analytic_cases=analytic,configs_same_base_initial=32,
        identity_forward_cases=2*28*3,optimizer_updates=4,
        filter_cases=['conflict_projection','cap_norm','zero_safe','top16','conflict_can_reverse_descent','global_lag','zero_forward_gate'],
        source_sha256=e.sha(__file__),sources=e.sources(),
        total_optimizer_updates=4+sum(__import__('json').loads(p.read_text())['optimizer_updates']
            for p in (e.ROOT/'preflight_attempts').glob('*/preflight.json'))))
    print('PREFLIGHT PASS')


if __name__ == '__main__':
    main()
