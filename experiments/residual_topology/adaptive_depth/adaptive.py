"""Finite residual-path adjoints, cached exact suffix, heuristic adaptive stopping.

All forwards are ordinary residual forwards. No stopping error certificate is
claimed. A hybrid fallback completes the remaining prefix by exact local reverse
propagation, reusing the current graph and the already exact downstream suffix.
"""
import math
import torch
from torch.nn import functional as F
import train_feedback as tf


MODES = ('bp', 'local_exact') + tuple(f'k{k}' for k in range(9)) + (
    'adapt_010', 'adapt_003', 'hybrid_010')


def norm(xs):
    return math.sqrt(sum(float(x.detach().double().square().sum()) for x in xs))


class LocalGraph:
    def __init__(self, m, b, ps, groups):
        assert len(m.ops) == 8 and m.resid and not m.edges
        self.ps, self.groups = ps, groups
        self.inp = tf.embed(m, b)
        x = self.inp.detach()
        self.hs, self.us = [], []
        for op in m.ops:
            h = x.detach().requires_grad_(True)
            u = op(h, m.mask)
            self.hs.append(h)
            self.us.append(u)
            x = h.detach() + u.detach()
        h = x.detach().requires_grad_(True)
        z = m.head(m.norm(h[:, -1]))
        loss = F.cross_entropy(z, b[-1])
        self.q, *self.head = torch.autograd.grad(loss, (h, *(ps[i] for i in groups[-1])))
        self.z, self.loss = z.detach(), float(loss.detach())
        self.adj = [self.q] * 9
        self.vs = [None] * 8
        self.rounds = self.input_vjps = 0
        self.ratios = []

    def advance(self, measure_ratio=True):
        assert self.rounds < 8
        previous = self.adj
        self.rounds += 1
        # After round r-1, a_(9-r)..a_8 are exact. Their VJPs do not change.
        for j in range(9 - self.rounds):
            self.vs[j] = torch.autograd.grad(
                self.us[j], self.hs[j], grad_outputs=previous[j + 1], retain_graph=True
            )[0]
            self.input_vjps += 1
        new = [None] * 9
        new[-1] = self.q
        for j in range(7, -1, -1):
            new[j] = new[j + 1] + self.vs[j]
        # a0..a7 only. Terminal q is excluded from both numerator/denominator.
        if measure_ratio:
            numerator = norm([new[j] - previous[j] for j in range(8)])
            denominator = max(norm(new[:8]), 1e-30)
            ratio = numerator / denominator
            assert math.isfinite(ratio)
            self.ratios.append(ratio)
        self.adj = new

    def complete_exact_prefix(self):
        # After k rounds, a_(8-k)..a8 are exact in real arithmetic.
        # Sequential local reverse propagation completes only the missing prefix.
        missing = 8 - self.rounds
        for j in range(missing - 1, -1, -1):
            v = torch.autograd.grad(
                self.us[j], self.hs[j], grad_outputs=self.adj[j + 1], retain_graph=True
            )[0]
            self.input_vjps += 1
            self.adj[j] = self.adj[j + 1] + v
        return missing

    def parameter_grads(self):
        gs = [None] * len(self.ps)
        for j, u in enumerate([self.inp] + self.us):
            ids = self.groups[j]
            g = torch.autograd.grad(u, tuple(self.ps[i] for i in ids), grad_outputs=self.adj[j])
            for i, v in zip(ids, g):
                gs[i] = v.detach()
        for i, v in zip(self.groups[-1], self.head):
            gs[i] = v.detach()
        assert all(v is not None for v in gs)
        return tuple(gs)


def gradient(m, b, ps, groups, mode, force_fallback=False):
    assert mode in MODES
    if mode == 'bp':
        z = m(b)
        loss = F.cross_entropy(z, b[-1])
        gs = torch.autograd.grad(loss, ps)
        return z.detach(), float(loss.detach()), tuple(g.detach() for g in gs), dict(
            mode=mode, rounds=0, ratios=[], stop='full_bp', input_vjps=0,
            parameter_vjps=0, head_vjps=0, full_bp=1, prefix_vjps=0)
    graph = LocalGraph(m, b, ps, groups)
    prefix = 0
    if mode == 'local_exact':
        prefix = graph.complete_exact_prefix()
        stop = 'local_exact'
    elif mode.startswith('k'):
        for _ in range(int(mode[1:])):
            graph.advance(measure_ratio=False)
        stop = 'fixed'
    else:
        threshold = .03 if mode == 'adapt_003' else .10
        maximum = 4 if mode == 'hybrid_010' else 8
        stop = None
        for k in range(1, maximum + 1):
            graph.advance()
            if k >= 2 and graph.ratios[-1] <= threshold and not force_fallback:
                stop = 'threshold'
                break
        if stop is None:
            if mode == 'hybrid_010':
                prefix = graph.complete_exact_prefix()
                stop = 'exact_prefix_fallback'
            else:
                stop = 'exact_depth'
    gs = graph.parameter_grads()
    stats = dict(mode=mode, rounds=graph.rounds, ratios=graph.ratios, stop=stop,
                 input_vjps=graph.input_vjps, parameter_vjps=9, head_vjps=1,
                 full_bp=0, prefix_vjps=prefix)
    return graph.z, graph.loss, gs, stats


def error_metrics(gs, reference, groups):
    delta = [g - r for g, r in zip(gs, reference)]
    nr, ng, nd = norm(reference), norm(gs), norm(delta)
    dot = sum(float((g.double() * r.double()).sum()) for g, r in zip(gs, reference))
    block = []
    for ids in groups:
        a, d = norm([reference[i] for i in ids]), norm([delta[i] for i in ids])
        block.append(dict(reference_norm=a, absolute_error=d, relative_error=d / max(a, 1e-30)))
    return dict(reference_norm=nr, approximate_norm=ng, absolute_error=nd,
                relative_error=nd / max(nr, 1e-30), cosine=dot / max(nr * ng, 1e-30),
                blocks=block, max_block_relative_error=max(x['relative_error'] for x in block))
