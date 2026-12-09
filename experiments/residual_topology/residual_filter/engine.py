"""Bounded residual filter search. Training research, not a SOTA claim.

Backward filters preserve the forward and intentionally change its adjoint.
Forward gates are explicitly residual controls under the authorized side study.
"""
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'prior'))
import pilot
import adaptive as ad
import train_feedback as tf

STEPS, CUTOFF, EXTEND = 1800, 300, 3600
SCREEN_SEEDS = tuple(range(2026122700, 2026122704))
CONFIRM_SEEDS = tuple(range(2026122800, 2026122810))
VAL_ID, VAL_OOD = 2026122710, 2026122711
TEST_ID, TEST_OOD = 2026122812, 2026122813
CHECKS = (300, 900, 1800)
WORKERS = 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    assert not path.exists(), str(path)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def configurations():
    rows = []
    def add(name, family, kind, schedule='all', gain=1., lr=.001):
        rows.append(dict(name=name, family=family, kind=kind,
                         schedule=schedule, gain=gain, lr=lr))
    for label, lr in [('050', .0005), ('100', .001), ('200', .002)]:
        add('bp_lr' + label, 'baseline', 'bp', lr=lr)
    for gain in (0., .5, .75, 1.25, 1.5):
        for schedule in ('early', 'all'):
            add(f'gain{int(100*gain):03d}_{schedule}', 'backward', 'scalar', schedule, gain)
    for schedule in ('early', 'all'):
        add('ramp050_' + schedule, 'backward', 'ramp', schedule, .5)
    for kind in ('half', 'rms_half', 'align_half', 'conflict', 'cap', 'global'):
        for schedule in ('early', 'all'):
            add(kind + '_' + schedule, 'backward', kind, schedule)
    add('forward050', 'forward', 'forward_fixed', gain=.5)
    add('forward075', 'forward', 'forward_fixed', gain=.75)
    add('learned_scalar000', 'forward', 'learned_scalar', gain=0.)
    add('learned_diag010', 'forward', 'learned_diag', gain=.1)
    add('early_k4', 'reference', 'k4', 'early')
    assert len(rows) == 32 and len({r['name'] for r in rows}) == 32
    return {r['name']: r for r in rows}


CONFIGS = configurations()


class InputGain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain):
        ctx.gain = gain
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.gain, None


def filtered_branch(skip, branch, kind):
    """Token-local channel-space filters. No derivative of this chosen rule."""
    if kind == 'conflict':
        # Opposing components can be useful: this is a hypothesis, not descent.
        coeff = (skip * branch).sum(-1, keepdim=True).clamp_max(0.)
        coeff = coeff / skip.square().sum(-1, keepdim=True).clamp_min(1e-24)
        return branch - coeff * skip
    if kind == 'cap':
        factor = skip.norm(dim=-1, keepdim=True) / branch.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return branch * factor.clamp_max(1.)
    if kind == 'align_half':
        ids = (skip * branch).argsort(dim=-1, descending=True, stable=True)[..., :16]
        mask = torch.zeros_like(branch).scatter_(-1, ids, 1.)
        return branch * mask
    raise ValueError(kind)


class FilterFork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind, owner, layer):
        ctx.kind, ctx.owner, ctx.layer = kind, owner, layer
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, skip, branch):
        if ctx.kind == 'global':
            # Raw branch/identity strength is measured before applying this gain.
            sn = float(skip.double().square().sum().sqrt())
            bn = float(branch.double().square().sum().sqrt())
            ctx.owner.observed[ctx.layer] = bn / max(sn, 1e-12)
            branch = branch * float(ctx.owner.gains[ctx.layer])
        else:
            branch = filtered_branch(skip, branch, ctx.kind)
        return skip + branch, None, None, None


class SearchModel(nn.Module):
    def __init__(self, seed, config):
        super().__init__()
        torch.manual_seed(seed)
        self.core = pilot.Model('A', True, 'native')
        self.config = copy.deepcopy(config)
        self.base_initial = pilot.digest(self.core.parameters())
        self.t = 0
        self.ema = np.ones(8, dtype=np.float64)
        self.gains = np.ones(8, dtype=np.float64)
        self.observed = [None] * 8
        masks = []
        for j in range(8):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 27100, j]))
            a = np.zeros(32, dtype=np.float32)
            a[rng.permutation(32)[:16]] = 1.
            masks.append(torch.from_numpy(a))
        self.register_buffer('half_masks', torch.stack(masks))
        if config['kind'] == 'learned_scalar':
            self.residual_gate = nn.Parameter(torch.full((8,), config['gain']))
        elif config['kind'] == 'learned_diag':
            self.residual_gate = nn.Parameter(torch.full((8, 32), config['gain']))

    def active(self):
        return self.config['schedule'] == 'all' or self.t <= CUTOFF

    def forward(self, batch):
        c, m = self.config, self.core
        if c['kind'] in ('bp', 'k4') or not self.active():
            return m(batch)
        x = tf.embed(m, batch)
        for j, op in enumerate(m.ops):
            kind = c['kind']
            if kind in ('scalar', 'ramp', 'half', 'rms_half'):
                gain = c['gain']
                if kind == 'ramp':
                    horizon = CUTOFF if c['schedule'] == 'early' else STEPS
                    gain = .5 + .5 * min(1., max(0., (self.t - 1) / (horizon - 1)))
                elif kind in ('half', 'rms_half'):
                    gain = self.half_masks[j] * (math.sqrt(2.) if kind == 'rms_half' else 1.)
                x = op(InputGain.apply(x, gain), m.mask) + x
            elif kind in ('conflict', 'cap', 'align_half', 'global'):
                skip, branch = FilterFork.apply(x, kind, self, j)
                x = op(branch, m.mask) + skip
            elif kind == 'forward_fixed':
                x = c['gain'] * op(x, m.mask) + x
            elif kind in ('learned_scalar', 'learned_diag'):
                x = self.residual_gate[j] * op(x, m.mask) + x
            else:
                raise ValueError(kind)
        return m.head(m.norm(x[:, -1]))

    def controller_update(self):
        if self.config['kind'] == 'global' and self.active():
            assert all(x is not None and math.isfinite(x) for x in self.observed)
            self.ema = .95 * self.ema + .05 * np.asarray(self.observed)
            target = math.exp(float(np.log(np.maximum(self.ema, 1e-12)).mean()))
            self.gains = np.clip(target / np.maximum(self.ema, 1e-12), .5, 1.5)


def make(seed, name):
    model = SearchModel(seed, CONFIGS[name])
    ps = tuple(model.parameters())
    opt = torch.optim.AdamW(ps, lr=CONFIGS[name]['lr'], weight_decay=.01, foreach=False)
    return model, ps, opt, np.random.default_rng(700000 + seed)


def train_step(m, ps, opt, batch, step):
    m.t = step
    opt.zero_grad(set_to_none=True)
    if m.config['kind'] == 'k4' and m.active():
        _, _, groups = tf.groups(m.core)
        logits, loss, grads, detail = ad.gradient(m.core, batch, ps, groups, 'k4')
        for p, g in zip(ps, grads):
            p.grad = g
        calls = detail['input_vjps'] + detail['parameter_vjps'] + detail['head_vjps']
    else:
        logits = m(batch)
        value = F.cross_entropy(logits, batch[-1])
        value.backward()
        loss, calls = float(value.detach()), 1
    gn = float(torch.nn.utils.clip_grad_norm_(ps, 1.))
    assert math.isfinite(loss) and math.isfinite(gn)
    opt.param_groups[0]['lr'] = m.config['lr'] * min(1., step / 30)
    opt.step()
    m.controller_update()
    return loss, gn, int((logits.detach().argmax(-1) == batch[-1]).sum()), calls


def checkpoint(m, opt, rng, path):
    torch.save(dict(model=m.state_dict(), optimizer=opt.state_dict() if m.t in (STEPS, EXTEND) else None,
                    data_rng=rng.bit_generator.state, step=m.t,
                    controller_ema=m.ema.tolist(), controller_gains=m.gains.tolist(),
                    config=m.config), path)
    return sha(path)


def run(job):
    phase, seed, name, end = job
    folder = ROOT / phase
    key = f'{seed}_{name}'
    assert not (folder / (key + '.json')).exists()
    m, ps, opt, rng = make(seed, name)
    val = pilot.sample(np.random.default_rng(VAL_ID), 1024, 'addition')
    ood = pilot.sample(np.random.default_rng(VAL_OOD), 1024, 'addition', True)
    trace, curve, checkpoints = [], [], []
    chain = hashlib.sha256()
    total_cpu = total_wall = 0.
    final = None
    try:
        with sdpa_kernel(SDPBackend.MATH):
            for t in range(1, end + 1):
                start_cpu, start_wall = time.process_time(), time.perf_counter()
                batch = pilot.sample(rng, 16, 'addition')
                bh = pilot.digest(batch)
                chain.update(bytes.fromhex(bh))
                loss, gn, correct, calls = train_step(m, ps, opt, batch, t)
                cpu, wall = time.process_time() - start_cpu, time.perf_counter() - start_wall
                total_cpu += cpu
                total_wall += wall
                rec = dict(step=t, batch_sha=bh, loss=loss, grad_norm=gn,
                           train_correct=correct, cpu=cpu, wall=wall,
                           autograd_calls=calls)
                if m.config['kind'] == 'global' and m.active():
                    rec['next_gains'] = m.gains.tolist()
                trace.append(rec)
                # Confirmation has no validation-guided choices or monitoring.
                if phase == 'screen' and t in CHECKS:
                    curve.append(dict(step=t, id=pilot.evaluate(m, val),
                                      ood=pilot.evaluate(m, ood), cpu=total_cpu))
                save = t == STEPS or (phase == 'confirm' and m.config['kind'] == 'bp' and t >= 500 and t % 100 == 0)
                if save:
                    p = folder / f'{key}_{t}.pt'
                    digest = checkpoint(m, opt, rng, p)
                    cp = dict(step=t, path=p.name, sha256=digest,
                              state_sha=pilot.digest(ps), cpu=total_cpu, wall=total_wall,
                              stream=chain.hexdigest())
                    checkpoints.append(cp)
                    if t == STEPS:
                        final = copy.deepcopy(cp)
                        if phase == 'screen':
                            final.update(id=curve[-1]['id'], ood=curve[-1]['ood'])
        assert final is not None
        result = dict(phase=phase, seed=seed, name=name, config=CONFIGS[name],
                      initial=m.base_initial, params=sum(p.numel() for p in ps),
                      requested=end, completed=end, failure=None,
                      final=final, checkpoints=checkpoints, trace=trace, curve=curve,
                      total_cpu=total_cpu, total_wall=total_wall,
                      stream=chain.hexdigest(), total_autograd_calls=sum(x['autograd_calls'] for x in trace))
        dump(folder / (key + '.json'), result)
        print('DONE', phase, seed, name, final.get('id'), final.get('ood'), round(total_cpu, 3), flush=True)
        return key
    except BaseException:
        dump(folder / (key + '.failure.json'), dict(phase=phase, seed=seed, name=name,
             completed=len(trace), trace=trace, error=traceback.format_exc()))
        return dict(failed=key)


def environment():
    def optional(path):
        p = Path(path)
        return p.read_text().strip() if p.exists() else 'not exposed'
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
                visible_cpus=os.cpu_count(), cpu_quota=optional('/sys/fs/cgroup/cpu.max'),
                memory_quota=optional('/sys/fs/cgroup/memory.max'), clock='not fixed or measured',
                workers=WORKERS, threads=1, backend='CPU FP32 math SDPA; deterministic algorithms', cuda=False)


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted([ROOT / 'engine.py', ROOT / 'preflight.py', ROOT / 'analysis' / 'evaluate.py', *(ROOT / 'prior').glob('*.py')])}


def protocol():
    return dict(version=1, date_jst='2026-12-09', base_commit='67f6527f8f9d8f5ef8ce20fb83ec44b56da715b0',
        configurations=CONFIGS, screen_seeds=SCREEN_SEEDS, confirm_seeds=CONFIRM_SEEDS,
        steps=STEPS, cutoff=CUTOFF, bp_extension=EXTEND, batch=16,
        validation=[VAL_ID, VAL_OOD, 1024], test=[TEST_ID, TEST_OOD, 2048],
        model='A ordinary residual, 8 untied pre-LN sublayers, width32, 4 heads, 17 tokens; 51424 base parameters, learned scalar +8 or diagonal +256',
        optimizer='AdamW lr by config, wd=.01, global clip1, warmup30, foreach=False; no resets; learned gates also have weight decay',
        data='Same seed -> same initial base parameters and ordered train stream, RNG700000+seed; synthetic Mod4 active slots1..4 train/ID and5..7 OOD; 16 logits, targets0..3',
        filters='Branch-input gradients only. Scalar early/all; ramp .5 atstep1 to1 at300/1800. Fixed16of32 perlayer masks, independent RNG[seed,27100,layer]; RMS-half times sqrt2. Alignment half selects16 largest elementwise branch*skip products, stable ties. Conflict removes negative projection onto skip pertoken. Cap branch L2 norm to skip L2 norm pertoken. Global raw branch/skip Frobenius ratio eachlayer, EMA .95, startones, nextstep gain geomean(EMA)/EMA clipped[.5,1.5]. Learned forward gates retain pre-LN, inspired controls not exact ReZero/LayerScale reproductions. No filter implies descent.',
        selection='Screen32configs x4seeds, finalValidation only. Tune BP among3LR eligible when meanID >= defaultBP(.001)meanID-2pp; choose largest meanOOD, thenID, thenname. Separately choose one backward and one forward winner. Prefer candidates with meanID >= tunedBPmeanID-2pp; if none eligible retain strongest and flag. Rank by meanOOD, thenID, thenname. k4 is descriptive reference only. Freeze names and checkpoints before fresh10seed confirmation. No changes after confirmation/Test.',
        timing='Training process_time primary/perf_counter secondary; include zero_grad,data/sample/hash,forward,gradient,filter/controller,clip,AdamW; exclude setup,validation,record append/checkpointIO. All jobs shuffled by RNG27199(screen)/28199(confirm), 4workers1thread, hardware clock uncontrolled. Baseline checkpoints500..3600 every100. Freeze both largest BP checkpointCPU<=candidate1800CPU and smallest BP checkpointCPU>=candidate1800CPU, only when candidate is within range. Primary uses conservative ceiling (BP receives at least candidate CPUtime); floor descriptive. This is observational CPU-budget comparison, not exact equal-time/isolated wall-clock throughput.',
        inference='Six primary two-sided paired t intervals, Bonferroni family95% (t df9 at1-.05/12) when10pairs: backward/forward each equal-updateOOD, equal-updateID, ceiling-budgetOOD. Conditional on fixedTestsets. Adoption per candidate requires meanEQ-OODgain>2pp, lowerEQ-OOD>0, lowerEQ-ID>-2pp, all10budget matches and lowerCeilingOOD>0, medianpairedCPUratio<=1.10. Failure to meet gates means not adopted, not universal ineffectiveness. BudgetID/floor contrasts descriptive. Exact ordered overlap and task-invariant multiset overlap audited.',
        stopping='All128screen runs and30confirmation runs fixed; no performance stopping, no seed removal. Nonfinite/exception preserved and aborts stage; any corrected rerun uses new lock. All test generated after training and model/time-match locks. No GPU claim or public benchmark SOTA.',
        sources=sources(), environment=environment())


def locked():
    p = json.loads((ROOT / 'protocol.json').read_text())
    assert p['sources'] == sources(), 'source lock mismatch'
    assert p['configurations'] == CONFIGS
    preflight = json.loads((ROOT / 'preflight.json').read_text())
    assert preflight['passed'] and preflight['sources'] == sources()
    return p


def execute(phase):
    locked()
    folder = ROOT / phase
    folder.mkdir(exist_ok=False)
    if phase == 'screen':
        jobs = [(phase, s, name, STEPS) for s in SCREEN_SEEDS for name in CONFIGS]
        order = 27199
    else:
        selection = json.loads((ROOT / 'selection_lock.json').read_text())
        assert selection['protocol_sha256'] == sha(ROOT / 'protocol.json')
        selected = [selection['baseline'], selection['backward'], selection['forward']]
        assert len(set(selected)) == 3
        jobs = [(phase, s, name, EXTEND if CONFIGS[name]['kind'] == 'bp' else STEPS)
                for s in CONFIRM_SEEDS for name in selected]
        order = 28199
    np.random.default_rng(order).shuffle(jobs)
    dump(folder / 'jobs.json', dict(jobs=jobs, protocol_sha256=sha(ROOT / 'protocol.json')))
    start = time.perf_counter()
    failures = []
    with mp.get_context('fork').Pool(WORKERS, initializer=pilot.worker) as pool:
        for i, key in enumerate(pool.imap_unordered(run, jobs), 1):
            if isinstance(key, dict):
                failures.append(key)
            print('PROGRESS', phase, i, len(jobs), key, flush=True)
    dump(folder / 'completion.json', dict(jobs=len(jobs), updates=sum(j[-1] for j in jobs),
         wall=time.perf_counter()-start, failures=failures,
         protocol_sha256=sha(ROOT / 'protocol.json')))
    assert not failures, 'Failed runs retained; no candidate selection permitted'


if __name__ == '__main__':
    if sys.argv[1] == 'lock':
        dump(ROOT / 'protocol.json', protocol())
        print('LOCKED', sha(ROOT / 'protocol.json'))
    elif sys.argv[1] in ('screen', 'confirm'):
        execute(sys.argv[1])
    else:
        raise ValueError(sys.argv[1])
