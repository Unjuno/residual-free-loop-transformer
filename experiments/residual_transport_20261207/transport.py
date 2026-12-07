"""Controlled local activation-adjoint transport. First-order CPU FP32 pilot.

Candidate forward values are exactly those of the no-residual model.
Non-native backward rules are surrogate adjoints, NOT exact derivatives.
"""
import argparse
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable
import pilot

STEPS = 1800
WORKERS = 4
RHO = .5
FLOOR = .1
EPS = 1e-12
ANGLE_EPS = 1e-6
TASKS = ('memory', 'addition')
SEEDS = {'discovery': tuple(range(2026121200, 2026121203)),
         'confirmation': tuple(range(2026121300, 2026121310))}
SPLITS = {'discovery': {'val': 2026121212, 'ood_val': 2026121213},
          'confirmation': {'val': 2026121312, 'ood_val': 2026121313,
                           'test': 2026121314, 'ood_test': 2026121315}}
METHODS = ('native', 'residual', 'lr2', 'raw_all', 'raw_gain_all',
           'normadd_all', 'ortho_all', 'ortho_query', 'ortho_floor_query',
           'floor_gain_query')
CANDIDATES = ('normadd_all', 'ortho_all', 'ortho_query', 'ortho_floor_query')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def unit(x):
    n = norm(x)
    return torch.where(n > EPS, x / n.clamp_min(EPS), torch.zeros_like(x))


def combine(a, b, method):
    """Per token, across feature dimension only; no batch coupling.

    a is local J.T @ b, where b may already be a surrogate adjoint.
    Tiny vectors (norm <= EPS) have zero unit direction. The projection is
    performed twice, and near-parallel remnants <= ANGLE_EPS are discarded.
    """
    if method in ('native', 'residual', 'lr2'):
        return a
    query = method.endswith('_query')
    aa, bb = (a[:, -1:, :], b[:, -1:, :]) if query else (a, b)
    na, nb = norm(aa), norm(bb)
    target = torch.maximum(na, FLOOR * nb) if 'floor' in method else na
    if method == 'raw_all':
        out = aa + RHO * bb
    elif method == 'raw_gain_all':
        out = unit(aa) * norm(aa + RHO * bb)
    elif method == 'floor_gain_query':
        out = unit(aa) * target
    elif method == 'normadd_all':
        out = unit(aa + RHO * na * unit(bb)) * na
    elif method in ('ortho_all', 'ortho_query', 'ortho_floor_query'):
        ua, ub = unit(aa), unit(bb)
        p = ub - (ub * ua).sum(-1, keepdim=True) * ua
        p = p - (p * ua).sum(-1, keepdim=True) * ua
        pn = norm(p)
        direction = torch.where(pn > ANGLE_EPS, p / pn.clamp_min(EPS), torch.zeros_like(p))
        out = unit(aa + RHO * target * direction) * target
    else:
        raise ValueError(method)
    if query:
        return torch.cat((a[:, :-1, :], out), dim=1)
    return out


def local_stats(a, b, h, method, layer):
    query = method.endswith('_query')
    if query:
        a, b, h = a[:, -1:, :], b[:, -1:, :], h[:, -1:, :]
    na, nb, nh = norm(a), norm(b), norm(h)
    valid = (na > EPS) & (nh > EPS)
    dots = (unit(a) * unit(h)).sum(-1, keepdim=True)
    return dict(layer=layer, native_mean=float(na.mean()), incoming_mean=float(nb.mean()),
                returned_mean=float(nh.mean()), zero_native=int((na <= EPS).sum()),
                floor_active=int((na < FLOOR * nb).sum()), tokens=na.numel(),
                cosine_min=float(dots[valid].min()) if valid.any() else None,
                cosine_mean=float(dots[valid].mean()) if valid.any() else None,
                ratio_median=float((nh / na.clamp_min(EPS)).median()))


class Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, method, records, layer):
        ctx.method, ctx.records, ctx.layer = method, records, layer
        ctx.set_materialize_grads(False)
        return x.view_as(x), x.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, a, b):
        if a is None and b is None:
            return None, None, None, None
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        h = combine(a, b, ctx.method)
        if ctx.records is not None:
            ctx.records.append(local_stats(a, b, h, ctx.method, ctx.layer))
        return h, None, None, None


class Attach(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, bypass):
        if y.shape != bypass.shape or y.dtype != bypass.dtype or y.device != bypass.device:
            raise ValueError('The adjoint bridge requires identical shape/dtype/device')
        return y.view_as(y)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        return g, g


class Model(pilot.Model):
    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__('A', method == 'residual', 'native')
        self.method = method
        self.records = None
        self.force_native_wrapper = False

    def forward(self, batch, capture=False):
        src, dst, start, bits, _ = batch
        x = torch.cat([self.src(src) + self.dst(dst) + self.role.weight[0],
                       (self.src(start) + self.hop(bits) + self.role.weight[1])[:, None]], 1)
        self.input_state = x
        if capture:
            x.retain_grad()
        wrapped = torch.is_grad_enabled() and (self.method not in ('native', 'residual', 'lr2')
                                               or self.force_native_wrapper)
        for layer, op in enumerate(self.ops, 1):
            if wrapped:
                native, bypass = Fork.apply(x, self.method, self.records, layer)
                y = Attach.apply(op(native, self.mask), bypass)
            else:
                y = op(x, self.mask)
            x = x + y if self.method == 'residual' else y
        return self.head(self.norm(x[:, -1]))


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .999),
                             eps=1e-8, weight_decay=.01, foreach=False, fused=False)


def environment():
    def optional(path):
        return Path(path).read_text().strip() if Path(path).is_file() else 'not exposed'
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                cpu_model=next((s.strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                                if s.startswith('model name')), 'unknown'),
                platform=platform.platform(), visible_cpus=os.cpu_count(),
                affinity=sorted(os.sched_getaffinity(0)), cpu_quota=optional('/sys/fs/cgroup/cpu.max'),
                memory_limit=optional('/sys/fs/cgroup/memory.max'), clock='not fixed or measured',
                workers=WORKERS, threads_per_worker=1, cuda_available=torch.cuda.is_available(),
                dtype='FP32', backend='PyTorch CPU SDPA', deterministic_algorithms=True,
                foreach=False, fused=False, higher_order_derivatives='not supported for surrogate rules')


def sources():
    return {name: sha(name) for name in ('transport.py', 'pilot.py')}


def check_lock():
    protocol = json.loads(Path('protocol.json').read_text())
    assert sources() == protocol['source_hashes'], 'Source changed after lock'
    return protocol


def diagnostic(model, batch):
    original = model.method
    grads, logits, rows = {}, {}, {}
    for name, method in (('exact', 'residual' if original == 'residual' else 'native'),
                         ('transport', original)):
        model.method = method
        model.records = []
        model.zero_grad(set_to_none=True)
        z = model(batch, True)
        loss = F.cross_entropy(z, batch[-1])
        loss.backward()
        grads[name] = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        logits[name] = z.detach()
        rows[name] = dict(loss=float(loss.detach()), query_input_norm=float(model.input_state.grad[:, -1].norm()),
                          local=model.records)
    model.method, model.records = original, None
    assert torch.equal(logits['exact'], logits['transport']), 'Candidate changed forward'
    a, b = grads['exact'], grads['transport']
    rows['param_cosine'] = float(F.cosine_similarity(a, b, dim=0))
    rows['param_norm_ratio'] = float(b.norm() / a.norm().clamp_min(EPS))
    rows['forward_bitwise_equal'] = True
    model.zero_grad(set_to_none=True)
    return rows


def validation_sets(phase, task):
    s = SPLITS[phase]
    return {'val': pilot.sample(np.random.default_rng(s['val']), 512, task),
            'ood_val': pilot.sample(np.random.default_rng(s['ood_val']), 512, task, True)
            if task == 'addition' else None}


def run(job):
    phase, task, seed, method = job
    name = f'{task}_{seed}_{method}'
    path = Path('runs') / phase / (name + '.json')
    if path.exists():
        raise FileExistsError(path)
    check_lock()
    torch.manual_seed(seed)
    model = Model(method)
    initial = pilot.digest(model.parameters())
    opt = optimizer(model)
    rng = np.random.default_rng(700000 + seed)
    batch0 = pilot.sample(np.random.default_rng(700000 + seed), pilot.BATCH, task)
    sets = validation_sets(phase, task)
    start = time.perf_counter()
    first = None
    curve, digests = [], []
    clips = done = attempted = 0
    seconds, failure = 0., None
    try:
        first = diagnostic(model, batch0)
        for k in range(1, STEPS + 1):
            tick = time.perf_counter()
            batch = pilot.sample(rng, pilot.BATCH, task)
            digests.append(pilot.digest(batch))
            opt.param_groups[0]['lr'] = (.002 if method == 'lr2' else .001) * min(1., k / 30)
            opt.zero_grad(set_to_none=True)
            z = model(batch)
            loss = F.cross_entropy(z, batch[-1])
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(loss) or not torch.isfinite(gn):
                raise FloatingPointError('Nonfinite loss or gradient norm')
            attempted += 1
            opt.step()
            done = k
            clips += int(gn > 1.)
            seconds += time.perf_counter() - tick
            if k in (1, 300, 600, 900, 1200, 1500, 1800):
                curve.append(dict(step=k, train_loss=float(loss.detach()), gradient_norm=float(gn),
                                  **{key: pilot.evaluate(model, value) if value is not None else None
                                     for key, value in sets.items()}))
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite final parameters')
    except Exception:
        failure = traceback.format_exc()
    final = None
    if failure is None:
        try:
            final = diagnostic(model, batch0)
        except Exception:
            failure = traceback.format_exc()
    weights = Path('weights') / phase / (name + '.pt')
    weights.parent.mkdir(parents=True, exist_ok=True)
    if weights.exists():
        raise FileExistsError(weights)
    torch.save(model.state_dict(), weights)
    row = dict(phase=phase, task=task, seed=seed, method=method, steps=done,
               optimizer_step_calls=attempted, failure=failure, initial=initial,
               params=sum(p.numel() for p in model.parameters()),
               stream=hashlib.sha256(b''.join(bytes.fromhex(d) for d in digests)).hexdigest(),
               batch_digests=digests, validation_hashes={k: pilot.digest(v) if v is not None else None
                                                       for k, v in sets.items()},
               curve=curve, clips=clips, training_seconds=seconds, wall_seconds=time.perf_counter()-start,
               initial_diagnostic=first, final_diagnostic=final,
               val=curve[-1]['val'] if curve else None, ood_val=curve[-1]['ood_val'] if curve else None,
               weight_path=str(weights), weight_sha256=sha(weights), param_digest=pilot.digest(model.parameters()),
               source_hashes=sources(), protocol_sha256=sha('protocol.json'))
    write_json(path, row)
    return {k: row[k] for k in ('task', 'seed', 'method', 'steps', 'failure', 'val', 'ood_val', 'training_seconds')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('discovery', 'confirmation'))
    p.add_argument('--workers', type=int, default=WORKERS)
    args = p.parse_args()
    check_lock()
    methods = METHODS
    if args.phase == 'confirmation':
        selection = json.loads(Path('selection.json').read_text())
        assert selection['source_hashes'] == sources()
        assert selection['eligible'], 'No innovation selected; confirmation is not scheduled'
        methods = ('native', 'residual', selection['selected_method'])
    jobs = list(itertools.product((args.phase,), TASKS, SEEDS[args.phase], methods))
    # Fixed shuffle avoids assigning the same method to a recurring scheduling slot.
    np.random.default_rng(2026121207 if args.phase == 'discovery' else 2026121307).shuffle(jobs)
    completion = Path(args.phase + '_completion.json')
    if completion.exists():
        raise FileExistsError(completion)
    write_json(args.phase + '_jobs.json', dict(jobs=jobs, source_hashes=sources(),
                                              protocol_sha256=sha('protocol.json'), environment=environment(),
                                              selection_sha256=sha('selection.json') if args.phase == 'confirmation' else None))
    start = time.perf_counter()
    rows = []
    with mp.get_context('fork').Pool(args.workers, initializer=pilot.worker) as pool:
        for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
            rows.append(row)
            print(json.dumps(dict(index=i, total=len(jobs), **row)), flush=True)
    write_json(completion, dict(planned=len(jobs), completed=sum(r['steps'] == STEPS and not r['failure'] for r in rows),
                                failed=sum(bool(r['failure']) for r in rows), wall_seconds=time.perf_counter()-start,
                                source_hashes=sources(), protocol_sha256=sha('protocol.json')))


if __name__ == '__main__':
    main()
