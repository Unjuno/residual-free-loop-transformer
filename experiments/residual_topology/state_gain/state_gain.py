"""Causal state-conditioned allocation of two-round local AdamW proposals.

All candidates retain the same standard residual forward model. No held-out
test is used; these are fixed-protocol exploratory validation experiments.
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import pilot
import train_feedback as tf
import residual_feedback as rf
import fast_directional as fast

STEPS = 1800
PERIOD = 20
PHASE = 300
FIT_SEEDS = tuple(range(2026122100, 2026122104))
EVAL_SEEDS = tuple(range(2026122200, 2026122210))
VAL_SEED, OOD_SEED = 2026122230, 2026122231
MODES = ('bp', 'two', 'teacher', 'phase', 'state', 'shuffled')
ALPHAS = (.01, .1, 1., 10.)
BASE_COMMIT = '377ee3e71a9613112051f6c593f0837b8a862b56'
SOURCES = ('pilot.py', 'train_feedback.py', 'residual_feedback.py',
           'fast_directional.py', 'state_gain.py')
FEATURE_NAMES = (['log_pre_loss', 'entropy', 'batch_accuracy',
                  'log_clipped_gradient_norm', 'log_proposal_norm'] +
                 [f'proposal_fraction_{j}' for j in range(10)] +
                 [f'log_gradient_fraction_{j}' for j in range(10)] +
                 [f'gradient_proposal_cosine_{j}' for j in range(10)] +
                 [f'log_relative_parameter_update_{j}' for j in range(10)])


def write_json(path, obj):
    path = Path(path)
    assert not path.exists(), str(path)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


@torch.no_grad()
def restore(pars, values):
    for p, v in zip(pars, values):
        p.copy_(v)


@torch.no_grad()
def ce(model, batch):
    return float(F.cross_entropy(model(batch), batch[-1]))


def norms(values, groups):
    return np.asarray([sum(float(values[i].double().square().sum())
                           for i in ids) ** .5 for ids in groups])


def unit_ball(v):
    return v / max(1., float(np.linalg.norm(v)))


def feature_vector(z, labels, loss, grads, proposal, old, groups, ns):
    gn = norms(grads, groups)
    wn = norms(old, groups)
    radius = float(np.linalg.norm(ns))
    gradient_norm = float(np.linalg.norm(gn))
    cosine = np.asarray([
        sum(float((grads[i].double() * proposal[i].double()).sum()) for i in ids)
        / max(gn[j] * ns[j], 1e-30) for j, ids in enumerate(groups)])
    prob = z.double().softmax(-1)
    entropy = float(-(prob * prob.clamp_min(1e-30).log()).sum(-1).mean())
    values = np.concatenate([
        [np.log(max(loss, 1e-8)), entropy,
         float(z.argmax(-1).eq(labels).float().mean()),
         np.log(max(gradient_norm, 1e-12)), np.log(max(radius, 1e-12))],
        ns / max(radius, 1e-30),
        np.log(np.maximum(gn / max(gradient_norm, 1e-30), 1e-8)),
        np.clip(cosine, -1., 1.),
        np.log(np.maximum(ns / np.maximum(wn, 1e-12), 1e-12))])
    assert len(values) == 45 and np.isfinite(values).all()
    return values


def teacher_coefficients(model, batch, names, pars, groups, z, proposal, ns):
    directions, check = rf.basis_from_grads(tuple(-x for x in proposal), pars, groups)
    assert len(directions) == 10 and np.allclose(check, ns, rtol=1e-12, atol=1e-14)
    b, h, _, _ = fast.directional(model, batch, names, pars, directions, z)
    radius = float(np.linalg.norm(ns))
    a = ns.copy()
    lip = max(float(np.linalg.eigvalsh(h)[-1]), 1e-12)
    hist = [float(b @ a + .5 * a @ h @ a)]
    for _ in range(16):
        a -= (b + h @ a) / lip
        a *= min(1., radius / max(float(np.linalg.norm(a)), 1e-30))
        hist.append(float(b @ a + .5 * a @ h @ a))
    assert max(np.diff(hist)) < 1e-8
    return a / radius, hist


def predict(fitted, task, mode, phase, x):
    f = fitted[task]
    delta = np.asarray(f['phase_mean'])[phase].copy()
    if mode != 'phase':
        center = np.asarray(f['feature_phase_mean'])[phase]
        scale = np.asarray(f['feature_scale'])
        features = np.clip((x - center) / scale, -5., 5.)
        delta += features @ np.asarray(f[mode + '_weights'])
    return delta


def step(model, batch, task, k, mode, opt, names, pars, groups, fitted,
         monitor=None, force_reject=False):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]['lr'] = .001 * min(1., k / 30)
    if mode == 'bp':
        z = model(batch)
        loss = F.cross_entropy(z, batch[-1])
        loss.backward()
        z, loss = z.detach(), float(loss.detach())
        local_vjps, bp = 0, 1
    else:
        z, loss, gs, local_vjps = rf.local(model, batch, pars, groups, 2)
        for p, g in zip(pars, gs):
            p.grad = g
        bp = 0
    grad_norm = float(torch.nn.utils.clip_grad_norm_(pars, 1.))
    assert np.isfinite(loss) and np.isfinite(grad_norm)
    scored = mode not in ('bp', 'two') and (k - 1) % PERIOD == 0
    old = [p.detach().clone() for p in pars] if scored else None
    opt.step()
    event = None
    if scored:
        exact = [p.detach().clone() for p in pars]
        proposal = tuple(p - q for p, q in zip(exact, old))
        ns = norms(proposal, groups)
        radius = float(np.linalg.norm(ns))
        assert radius > 0 and (ns > 1e-30).all()
        q0 = ns / radius
        x = feature_vector(z, batch[-1], loss, tuple(p.grad for p in pars), proposal, old, groups, ns)
        base_loss = ce(model, batch)
        diagnostic_start = time.perf_counter()
        base_monitor = ce(model, monitor) if monitor is not None else None
        diagnostic_seconds = time.perf_counter() - diagnostic_start if monitor is not None else 0.
        restore(pars, old)
        hist = None
        if mode == 'teacher':
            q, hist = teacher_coefficients(model, batch, names, pars, groups, z, proposal, ns)
        else:
            delta = predict(fitted, task, mode, (k - 1) // PHASE, x)
            q = unit_ball(q0 + delta)
        applied = radius * q
        candidate = list(old)
        for j, ids in enumerate(groups):
            for i in ids:
                candidate[i] = old[i] + proposal[i] * float(applied[j] / ns[j])
        restore(pars, candidate)
        candidate_loss = ce(model, batch)
        diagnostic_start = time.perf_counter()
        candidate_monitor = ce(model, monitor) if monitor is not None else None
        diagnostic_seconds += time.perf_counter() - diagnostic_start if monitor is not None else 0.
        accepted = candidate_loss < base_loss - 1e-7 and not force_reject
        if not accepted:
            restore(pars, exact)
            assert all(torch.equal(p, v) for p, v in zip(pars, exact))
        actual_norms = norms(tuple(p.detach() - v for p, v in zip(pars, old)), groups)
        assert float(np.linalg.norm(actual_norms)) <= radius + 2e-5
        # The label is the accepted teacher coefficient itself. No ratio clipping.
        target = q - q0 if accepted else np.zeros(10)
        event = dict(step=k, phase=(k - 1) // PHASE, accepted=bool(accepted),
                     features=x.tolist(), original_q=q0.tolist(), candidate_q=q.tolist(),
                     target_delta=target.tolist(), block_proposal_norms=ns.tolist(),
                     pre_loss=loss, base_loss=base_loss, candidate_loss=candidate_loss,
                     actual_loss=candidate_loss if accepted else base_loss,
                     monitor_base=base_monitor, monitor_candidate=candidate_monitor,
                     monitor_actual=candidate_monitor if accepted else base_monitor,
                     norm_before=radius, norm_after=float(np.linalg.norm(actual_norms)),
                     quadratic=hist, jvps=10 if mode == 'teacher' else 0,
                     guard_forwards=2, diagnostic_forwards=2 if monitor is not None else 0,
                     diagnostic_seconds=diagnostic_seconds, exact_restore=not accepted)
    return loss, grad_norm, local_vjps, bp, event


def run(job):
    stage, task, seed, mode = job
    path = Path(stage) / f'{task}_{seed}_{mode}.json'
    assert not path.exists()
    model, names, pars, groups = tf.setup(seed)
    initial = pilot.digest(pars)
    opt = torch.optim.AdamW(pars, lr=.001, weight_decay=.01, foreach=False)
    rng = np.random.default_rng(700000 + seed)
    stream = hashlib.sha256()
    monitor_stream = hashlib.sha256()
    fit = json.loads(Path('fitted.json').read_text())['models'] if stage == 'evaluation' else None
    val = pilot.sample(np.random.default_rng(VAL_SEED), 512, task) if stage == 'evaluation' else None
    ood = pilot.sample(np.random.default_rng(OOD_SEED), 512, task, True) if stage == 'evaluation' and task == 'addition' else None
    events, trace, curves = [], [], []
    seconds = 0.
    counts = dict(local_vjps=0, full_bp=0, jvp_directions=0, guard_forwards=0, diagnostic_forwards=0)
    done, failure = 0, None
    wall = time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1, STEPS + 1):
                batch = pilot.sample(rng, pilot.BATCH, task)
                stream.update(bytes.fromhex(pilot.digest(batch)))
                monitor = None
                if mode not in ('bp', 'two') and (k - 1) % PERIOD == 0:
                    monitor = pilot.sample(np.random.default_rng(np.random.SeedSequence([909000, seed, k])), 16, task)
                    monitor_stream.update(bytes.fromhex(pilot.digest(monitor)))
                start = time.perf_counter()
                loss, gn, lv, bp, event = step(model, batch, task, k, mode, opt, names, pars, groups, fit, monitor)
                seconds += time.perf_counter() - start
                done = k
                counts['local_vjps'] += lv
                counts['full_bp'] += bp
                trace.append([loss, gn])
                if event is not None:
                    events.append(event)
                    counts['jvp_directions'] += event['jvps']
                    counts['guard_forwards'] += event['guard_forwards']
                    counts['diagnostic_forwards'] += event['diagnostic_forwards']
                if k % 300 == 0 and stage == 'evaluation':
                    curves.append(dict(step=k, val=pilot.evaluate(model, val),
                                       ood=pilot.evaluate(model, ood) if ood is not None else None,
                                       seconds=seconds))
        except (RuntimeError, AssertionError, FloatingPointError) as e:
            failure = repr(e)
    weights = path.with_suffix('.pt')
    torch.save(model.state_dict(), weights)
    result = dict(stage=stage, task=task, seed=seed, mode=mode, steps=done,
                  requested=STEPS, failure=failure, initial=initial,
                  stream=stream.hexdigest(), monitor_stream=monitor_stream.hexdigest(),
                  params=sum(p.numel() for p in pars), seconds=seconds,
                  wall_seconds=time.perf_counter() - wall, counts=counts,
                  diagnostic_seconds=sum(e['diagnostic_seconds'] for e in events),
                  seconds_excluding_monitor=seconds-sum(e['diagnostic_seconds'] for e in events),
                  events=events, trace=trace, curve=curves, weights_sha256=tf.sha(weights))
    write_json(path, result)
    return result


def build_fit(rows, alpha, shuffle=False):
    x = np.asarray([r['features'] for r in rows])
    y = np.asarray([r['target_delta'] for r in rows])
    phase = np.asarray([r['phase'] for r in rows])
    if shuffle:
        # Fixed cyclic reassignment among training seeds at the exact same step.
        # Each full 10-vector is moved intact; no held-out seed enters a fold.
        y = y.copy()
        for k in sorted({r['step'] for r in rows}):
            ix = sorted([i for i, r in enumerate(rows) if r['step'] == k], key=lambda i: rows[i]['seed'])
            assert len(ix) >= 2
            y[ix] = y[np.roll(ix, 1)]
    xm = np.stack([x[phase == p].mean(0) for p in range(6)])
    ym = np.stack([y[phase == p].mean(0) for p in range(6)])
    xc = x - xm[phase]
    scale = np.maximum(np.sqrt(np.mean(xc * xc, axis=0)), 1e-6)
    xx = np.clip(xc / scale, -5., 5.)
    yy = y - ym[phase]
    weights = np.linalg.solve(xx.T @ xx / len(xx) + alpha * np.eye(xx.shape[1]), xx.T @ yy / len(xx))
    return dict(phase_mean=ym.tolist(), feature_phase_mean=xm.tolist(), feature_scale=scale.tolist(),
                state_weights=weights.tolist(), shuffled_weights=weights.tolist())


def score_fit(fit, rows, kind):
    errors = []
    for r in rows:
        pred = predict({'task': fit}, 'task', kind, r['phase'], np.asarray(r['features']))
        q0 = np.asarray(r['original_q'])
        q = unit_ball(q0 + pred)
        target = q0 + np.asarray(r['target_delta'])
        errors.append(float(np.sum((q - target) ** 2)))
    return float(np.mean(errors))


def fit_models():
    start = time.perf_counter()
    inputs, models, diagnostics = {}, {}, {}
    for task in pilot.TASKS:
        rows = []
        for seed in FIT_SEEDS:
            path = Path('collection') / f'{task}_{seed}_teacher.json'
            data = json.loads(path.read_text())
            assert data['failure'] is None and data['steps'] == STEPS and len(data['events']) == 90
            inputs[str(path)] = tf.sha(path)
            rows.extend([dict(e, seed=seed) for e in data['events']])
        cv = []
        for alpha in ALPHAS:
            folds = []
            for held in FIT_SEEDS:
                train = [r for r in rows if r['seed'] != held]
                valid = [r for r in rows if r['seed'] == held]
                f = build_fit(train, alpha)
                sf = build_fit(train, alpha, True)
                folds.append(dict(seed=held, state=score_fit(f, valid, 'state'),
                                  phase=score_fit(f, valid, 'phase'),
                                  shuffled=score_fit(sf, valid, 'shuffled')))
            cv.append(dict(alpha=alpha, folds=folds,
                           state_mean=float(np.mean([r['state'] for r in folds]))))
        chosen = min(cv, key=lambda r: (r['state_mean'], -r['alpha']))['alpha']
        chosen_shuffle = min(cv, key=lambda r: (np.mean([f['shuffled'] for f in r['folds']]), -r['alpha']))['alpha']
        f = build_fit(rows, chosen)
        sf = build_fit(rows, chosen_shuffle, True)
        assert np.allclose(f['phase_mean'], sf['phase_mean'], atol=1e-15)
        f['shuffled_weights'] = sf['shuffled_weights']
        f['alpha'] = chosen
        f['shuffled_alpha'] = chosen_shuffle
        models[task] = f
        diagnostics[task] = cv
    return dict(models=models, cv=diagnostics, inputs=inputs, events=720,
                feature_names=FEATURE_NAMES, fit_seconds=time.perf_counter() - start,
                rule='phase-centered standardized ridge; four seed-held-out folds; each state/shuffled alpha selected on true coefficient error with same grid and folds; exact-step training-seed cyclic vector labels; no validation/Test/monitor labels')


def preflight():
    pilot.worker()
    dummy = {t: dict(phase_mean=np.zeros((6, 10)).tolist(),
                     feature_phase_mean=np.zeros((6, 45)).tolist(), feature_scale=np.ones(45).tolist(),
                     state_weights=np.zeros((45, 10)).tolist(), shuffled_weights=np.zeros((45, 10)).tolist())
             for t in pilot.TASKS}
    rejection, derivatives = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for task, mode in itertools.product(pilot.TASKS, ('teacher', 'phase', 'state', 'shuffled')):
            m, n, p, g = tf.setup(FIT_SEEDS[0])
            ref, rn, rp, rg = tf.setup(FIT_SEEDS[0])
            opt = torch.optim.AdamW(p, lr=.001, weight_decay=.01, foreach=False)
            ropt = torch.optim.AdamW(rp, lr=.001, weight_decay=.01, foreach=False)
            b = pilot.sample(np.random.default_rng(999), 16, task)
            _, _, _, _, e = step(m, b, task, 1, mode, opt, n, p, g, dummy, force_reject=True)
            step(ref, b, task, 1, 'two', ropt, rn, rp, rg, dummy)
            assert all(torch.equal(a, b) for a, b in zip(p, rp))
            assert all(torch.equal(opt.state[a][key], ropt.state[b][key]) for a, b in zip(p, rp) for key in opt.state[a])
            assert e['actual_loss'] == ce(m, b)
            rejection.append(dict(task=task, mode=mode, exact_weights=True, exact_optimizer=True))
        for task in pilot.TASKS:
            m, n, p, g = tf.setup(FIT_SEEDS[0])
            b = pilot.sample(np.random.default_rng(1001), 16, task)
            z = m(b)
            true = torch.autograd.grad(F.cross_entropy(z, b[-1]), p)
            zz, loss, approx, _ = rf.local(m, b, p, g, 2)
            z8, _, exact, _ = rf.local(m, b, p, g, 8)
            assert torch.equal(z, zz) and torch.equal(z, z8)
            norm = sum(float(v.double().square().sum()) for v in true) ** .5
            err = sum(float((a.double()-b.double()).square().sum()) for a, b in zip(true, exact)) ** .5 / norm
            assert err < 2e-5
            directions, ns = rf.basis_from_grads(approx, p, g)
            bb, h, _, _ = fast.directional(m, b, n, p, directions, z.detach())
            ref = np.asarray([sum(float((a.double()*b.double()).sum()) for a,b in zip(true,d)) for d in directions])
            jerr = float(np.max(np.abs(bb-ref)))
            assert jerr < 3e-6
            gram = np.asarray([[sum(float((a.double()*b.double()).sum()) for a,b in zip(u,v)) for v in directions] for u in directions])
            assert np.max(np.abs(gram-np.eye(10))) < 2e-6
            derivatives.append(dict(task=task, forward_exact=True, order8_relative_error=err,
                                    jvp_directional_error=jerr, block_gram_error=float(np.max(np.abs(gram-np.eye(10))))))
    return dict(rejection=rejection, derivatives=derivatives, optimizer_updates=16,
                local_vjps=616, full_bp_gradient_calls=2, jvp_directions=40,
                guard_forwards=16, rejection_verification_forwards=8)


def create_protocol():
    sources = {f: tf.sha(f) for f in SOURCES}
    jobs = [('collection', t, s, 'teacher') for t, s in itertools.product(pilot.TASKS, FIT_SEEDS)]
    evaluation = [('evaluation', t, s, m) for t, s, m in itertools.product(pilot.TASKS, EVAL_SEEDS, MODES)]
    np.random.default_rng(2026122232).shuffle(jobs)
    np.random.default_rng(2026122233).shuffle(evaluation)
    return dict(base_commit=BASE_COMMIT, sources=sources, collection_jobs=jobs, evaluation_jobs=evaluation,
                steps=STEPS, period=PERIOD, phase=PHASE, val_seed=VAL_SEED, ood_seed=OOD_SEED,
                fit_seeds=FIT_SEEDS, evaluation_seeds=EVAL_SEEDS, features=FEATURE_NAMES,
                train_rng='700000 + seed', monitor_rng='SeedSequence([909000, seed, step]); diagnostic only',
                teacher='10 disjoint actual AdamW directions; full JVP/GGN; 16 projected iterations; start original proposal; accepted normalized coefficients without clipping',
                target='accepted a/r - original block norms/r; rejected zero; preserve original AdamW moments',
                predictors='six phase means; 45 causal state features; phase-centered ridge alpha in [.01,.1,1,10], independent state and shuffled selection on same true fold targets; 4 leave-one-seed-out folds; exact-step cyclic seed-label shuffle; prediction projection to unit L2 ball',
                guard='same training batch CE lower by >1e-7 than exact original proposal; rejection exact copy; 2 guard and 2 monitor forwards',
                architecture='standard residual; width32; 4 heads; 8 alternating attention/MLP sublayers; 17tokens; 51424 backbone parameters',
                optimizer='AdamW lr.001 warmup30 weight_decay.01 clip1 foreachFalse; batch16; 1800updates',
                backend='CPU deterministic FP32 math SDPA; GGN and regression FP64; one intra-op thread/worker',
                workers=4, clock='uncontrolled', python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, cpu=next((l for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')), 'unknown'),
                visible_cpus=os.cpu_count(), cpu_quota='not exposed', test='not generated or evaluated',
                H='State-conditioned allocation exceeds phase, shuffled and BP on Mod4 OOD by >2pp, with Memory noninferior to BP by -2pp',
                T='8 teacher collection runs and 120 fixed evaluation runs; 10 paired evaluation seeds; all1800updates; no early outcome stopping; numerical failures retained',
                D='4 primary paired contrasts: Mod4 state-phase, state-shuffled, state-bp, Memory state-bp; Bonferroni family95% two-sided t intervals (perCI98.75%,df9). PASS iff each OOD mean>2pp and lower>0, Memory lower>-2pp. FAIL if any OOD mean<=0 or Memory mean<=-2pp; otherwise UNCERTAIN. No time efficiency PASS unless actual measured end-to-end cost also improves; exploratory validation only, no independent Test',
                C='teacher optimizes same-batch loss, approximation-direction error, optimizer moment mismatch, coarse phase, seed/trajectory confounding, controller distribution shift',
                U='n10 paired seeds; synthetic tasks; shared validation examples; finite example error not added as independent seed uncertainty; no controlled FLOP/time budget; multiple research iterations; locally frozen not external preregistration')


def check_lock():
    p = json.loads(Path('protocol.json').read_text())
    assert all(tf.sha(f) == h for f, h in p['sources'].items())
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('prepare', 'collect', 'fit', 'evaluate'))
    ap.add_argument('--limit', type=int, default=4)
    args = ap.parse_args()
    if args.stage == 'prepare':
        Path('collection').mkdir(exist_ok=False)
        Path('evaluation').mkdir(exist_ok=False)
        write_json('protocol.json', create_protocol())
        write_json('preflight.json', preflight())
        print('prepared and preflight passed', flush=True)
        return
    p = check_lock()
    assert len(json.loads(Path('preflight.json').read_text())['rejection']) == 8
    if args.stage == 'fit':
        fitted = fit_models()
        write_json('fitted.json', fitted)
        write_json('evaluation_lock.json', dict(fitted_sha256=tf.sha('fitted.json'),
                                               collection_sha256=fitted['inputs'], jobs=p['evaluation_jobs']))
        print(json.dumps(dict(fit_seconds=fitted['fit_seconds'], chosen={t:f['alpha'] for t,f in fitted['models'].items()}, cv=fitted['cv'])), flush=True)
        return
    jobs = p['collection_jobs' if args.stage == 'collect' else 'evaluation_jobs']
    if args.stage == 'evaluate':
        lock = json.loads(Path('evaluation_lock.json').read_text())
        assert lock['fitted_sha256'] == tf.sha('fitted.json') and lock['jobs'] == jobs
        assert all(tf.sha(f) == h for f,h in lock['collection_sha256'].items())
    pending = [j for j in jobs if not (Path(j[0]) / f'{j[1]}_{j[2]}_{j[3]}.json').exists()][:args.limit]
    print('running', len(pending), 'jobs', flush=True)
    if not pending:
        return
    with mp.get_context('fork').Pool(4, initializer=pilot.worker) as pool:
        for r in pool.imap_unordered(run, pending):
            print(json.dumps(dict(stage=r['stage'], task=r['task'], seed=r['seed'], mode=r['mode'],
                                  steps=r['steps'], failure=r['failure'], seconds=r['seconds'],
                                  final=r['curve'][-1] if r['curve'] else None)), flush=True)


if __name__ == '__main__':
    main()
