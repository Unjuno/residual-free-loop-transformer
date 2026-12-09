"""Locked 14-arm, 8-seed validation-only adaptive path-depth experiment."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import pilot
import train_feedback as tf
import adaptive as ad

BASE = 'dfefa44936a995b23f079339541ed051f19225b4'
SEEDS = {'addition': list(range(2026122500, 2026122506)), 'memory': list(range(2026122500, 2026122502))}
STEPS, VAL, OOD, SIZE = 1800, 2026122510, 2026122511, 512
CHECKS = (300, 600, 900, 1200, 1500, 1800)
SOURCES = ('pilot.py', 'train_feedback.py', 'fast_directional.py', 'residual_feedback.py', 'adaptive.py', 'experiment.py', 'preflight.py')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def train_step(m, b, ps, gr, opt, mode, step, diagnose=False):
    start = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    z, loss, gs, stats = ad.gradient(m, b, ps, gr, mode)
    gradient_seconds = time.perf_counter() - start
    diagnostics = None
    ds = time.perf_counter()
    if diagnose:
        zr, lr, reference, _ = ad.gradient(m, b, ps, gr, 'bp')
        assert torch.equal(z, zr)
        diagnostics = ad.error_metrics(gs, reference, gr)
        diagnostics.update(step=step, batch_sha=pilot.digest(b), reference_loss=lr)
    diagnostic_seconds = time.perf_counter() - ds if diagnose else 0.
    start = time.perf_counter()
    for p, g in zip(ps, gs):
        p.grad = g
    gn = float(torch.nn.utils.clip_grad_norm_(ps, 1.))
    assert np.isfinite(loss) and np.isfinite(gn)
    opt.param_groups[0]['lr'] = .001 * min(1., step / 30)
    opt.step()
    seconds = gradient_seconds + time.perf_counter() - start
    stats.update(step=step, loss=loss, unclipped_grad_norm=gn)
    return stats, diagnostics, seconds, diagnostic_seconds


def run(job):
    task, seed, mode = job
    path = Path('runs') / f'{task}_{seed}_{mode}.json'
    assert not path.exists() and not path.with_suffix('.pt').exists()
    m, n, ps, gr = tf.setup(seed)
    initial = pilot.digest(ps)
    opt = torch.optim.AdamW(ps, lr=.001, weight_decay=.01, foreach=False)
    rng = np.random.default_rng(700000 + seed)
    chain = hashlib.sha256()
    val = pilot.sample(np.random.default_rng(VAL), SIZE, task)
    ood = pilot.sample(np.random.default_rng(OOD), SIZE, task, True) if task == 'addition' else None
    curve, trace, diagnostic = [], [], []
    seconds = diagnostic_seconds = 0.
    done, failure = 0, None
    wall = time.perf_counter()
    if mode == 'bp':
        torch.save(m.state_dict(), Path('snapshots') / f'{task}_{seed}_0.pt')
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1, STEPS + 1):
                b = pilot.sample(rng, pilot.BATCH, task)
                chain.update(bytes.fromhex(pilot.digest(b)))
                stats, diag, sec, dsec = train_step(m, b, ps, gr, opt, mode, k, diagnose=k in CHECKS)
                done = k
                trace.append(stats)
                seconds += sec
                diagnostic_seconds += dsec
                if diag is not None:
                    diagnostic.append(diag)
                if k in CHECKS:
                    curve.append(dict(step=k, val=pilot.evaluate(m, val), ood=pilot.evaluate(m, ood) if ood is not None else None, seconds=seconds))
                if mode == 'bp' and k in (300, 900, 1800):
                    torch.save(m.state_dict(), Path('snapshots') / f'{task}_{seed}_{k}.pt')
        except Exception as e:
            failure = repr(e)
            path.with_suffix('.failure.txt').write_text(traceback.format_exc())
    weights = path.with_suffix('.pt')
    torch.save(m.state_dict(), weights)
    row = dict(task=task, seed=seed, mode=mode, steps=done, failure=failure,
               initial=initial, stream=chain.hexdigest(), params=sum(p.numel() for p in ps),
               seconds=seconds, diagnostic_seconds=diagnostic_seconds,
               wall_seconds=time.perf_counter() - wall, curve=curve, trace=trace,
               diagnostics=diagnostic, weights_sha256=sha(weights),
               counts={key: sum(x[key] for x in trace) for key in ('input_vjps', 'parameter_vjps', 'head_vjps', 'full_bp', 'prefix_vjps')},
               diagnostic_bp=len(diagnostic), val_sha=pilot.digest(val), ood_sha=pilot.digest(ood) if ood else None)
    path.write_text(json.dumps(row, allow_nan=False) + '\n')
    return {k: row[k] for k in ('task', 'seed', 'mode', 'steps', 'failure', 'seconds', 'counts')} | {'final': curve[-1] if curve else None}


def protocol():
    jobs = [(t, s, m) for t, seeds in SEEDS.items() for s in seeds for m in ad.MODES]
    np.random.default_rng(2026122512).shuffle(jobs)
    return dict(base_commit=BASE, date_jst='2026-12-09', jobs=jobs, seeds=SEEDS, modes=ad.MODES,
                steps=STEPS, batch=pilot.BATCH, width=pilot.WIDTH, val=VAL, ood=OOD, eval_size=SIZE,
                train_rng='700000+seed', checks=CHECKS, sources={f: sha(f) for f in SOURCES},
                policy='Ordinary residual forward, topology A, width32, 8 alternating attention/MLP sublayers. Fixed0..8 nonlinear local-VJP rounds with exact-suffix caching. adapt_010/.003: stop at first k>=2 with ||a_k-a_previous||/max(||a_k||,1e-30)<=.10/.03 over a0..a7, excluding terminal a8; else k8 exact-depth. hybrid_010 max4 then exact sequential local propagation through remaining prefix only, reuse graphs and exact suffix. local_exact: detached local graphs, sequential exact local inputVJP, then parameters. BP whole graph. Every arm same AdamW lr.001 warmup30 globalclip1 wd.01 foreachFalse. No selection/guard/calibration examples. Threshold is heuristic, no error certificate. Full BP diagnostics on actual preupdate training batches at6fixedsteps, never used in decisions. All failures retained; no pruning. Equal updates/examples, not equal FLOPs/time.',
                primary='3 prespecified adaptive-vs-BP paired Mod4 OOD comparisons. Simultaneous95% two-sided t intervals with Bonferroni3, df5. Quality gate lower CI > -2pp; rejection evidence upper CI < -2pp; else UNCERTAIN. Memory descriptive ceiling check n2. Efficiency gate for adoption: isolated frozen-gradient median time ratio vs BP <=.90 on each of4 fixed states; this timing is not end-to-end training. All conditions needed; passing would still require independent new-seed/test confirmation. No final Test generated. Fixed-depth grid/descriptive comparisons exploratory.',
                mechanism='Report threshold stopping vs maxdepth/fallback, per-step local VJP counts, diagnostic parameter-gradient relative error and per-block errors beforeclip. False-tolerance event = threshold stop and gradient rel error > selected rho threshold; this is diagnostic, not proof. Exact tolerance preflight <=2e-5 relative.',
                preflight='Independent diagnostic seeds2026122590/91; old supplied final checkpoints only for numerical correctness; no training outcome tuning. Cache matches old local(k) at all k; exact fallback/full BP near; diagnostic purity; explicit nilpotent counterexample.',
                timing='After main trainings and audits idle, one process one thread, four fixed states: tasks memory/addition x seed2026122500 step0/1800 BP checkpoints. Same deterministic diagnostic batch seed2513, all14 gradient modes, 2warmups+7 randomized paired repeats of5 gradient calls. Include build/gradient/stop costs, exclude optimizer/diagnostic. Report medians/ranges and matched BP ratios. Exact timing workload locked now.',
                selection='Validation-only exploration; source/protocol local lock, not external preregistration. No old evalsets reused; no test. All14 arms reported. Six new addition seeds and two new memory seeds, modest n.',
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
                visible_cpus=os.cpu_count(), affinity=len(os.sched_getaffinity(0)),
                quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else 'not exposed',
                backend='CPU FP32 math SDPA deterministic; norm accumulation FP64; 4 workers x1 thread; no paid GPU',
                clock='not fixed/measured', prior_archive_sha256='647a5f575c0c9434c687ad23a4f67a2877e2f350554dfbeba8aec8f4b0b94f68')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock-only', action='store_true')
    args = parser.parse_args()
    path = Path('protocol.json')
    if args.lock_only:
        assert not path.exists()
        path.write_text(json.dumps(protocol(), indent=2) + '\n')
        print('locked', sha(path))
    else:
        lock = json.loads(path.read_text())
        assert lock == json.loads(json.dumps(protocol()))
        pf = json.loads(Path('preflight.json').read_text())
        assert pf['passed'] is True
        Path('runs').mkdir(exist_ok=False)
        Path('snapshots').mkdir(exist_ok=False)
        start = time.perf_counter()
        with mp.get_context('fork').Pool(4, initializer=pilot.worker) as pool:
            for i, row in enumerate(pool.imap_unordered(run, lock['jobs']), 1):
                print(i, len(lock['jobs']), json.dumps(row), flush=True)
        Path('completion.json').write_text(json.dumps({'wall_seconds': time.perf_counter()-start, 'jobs': len(lock['jobs']), 'protocol_sha256': sha(path)}, indent=2)+'\n')
