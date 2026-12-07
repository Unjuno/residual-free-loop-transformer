"""Finite exhaustive AdamW state-retention grid with independent confirmation.

Only optimizer state changes at gates. Retention of v scales exp_avg_sq itself.
Common prefixes are checkpointed and reused exactly; all logical cells retained.
"""
import argparse
import copy
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import pilot
import factorial as original

BASE_COMMIT = "3a37542c6cfdce17b275c434792ef4ad3a9132d2"
GRID_SEEDS = tuple(range(2026121000, 2026121003))
CONFIRM_SEEDS = tuple(range(2026121100, 2026121110))
FRACTIONS = (0., .25, .5, .75, 1.)
STEPS = 1800
WORKERS = 4
BASELINE = "m100_v100_c0"
FULL_RESET = "m000_v000_c1"
SPLITS = {
    "discovery": dict(monitor=2026121011, val=2026121012, ood_val=2026121013),
    "confirmation": dict(monitor=2026121111, val=2026121112,
                         ood_val=2026121113, test=2026121114, ood_test=2026121115),
}
POLICIES = [dict(policy_id=f"m{round(m*100):03d}_v{round(v*100):03d}_c{c}",
                 retain_m=m, retain_v=v, reset_counter=bool(c))
            for m, v, c in itertools.product(FRACTIONS, FRACTIONS, (0, 1))]
POLICY_MAP = {p["policy_id"]: p for p in POLICIES}
assert len(POLICY_MAP) == 50


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def environment():
    def read_optional(p):
        return Path(p).read_text().strip() if Path(p).is_file() else "not exposed"
    return dict(python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, platform=platform.platform(),
                cpu_model=next((l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                                if l.startswith('model name')), 'unknown'),
                visible_cpus=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
                cpu_quota=read_optional('/sys/fs/cgroup/cpu.max'),
                memory_limit=read_optional('/sys/fs/cgroup/memory.max'),
                clock="not measured or fixed", workers=WORKERS, threads_per_worker=1,
                cuda_available=torch.cuda.is_available(), precision="CPU FP32",
                deterministic_algorithms=True, attention="PyTorch CPU SDPA",
                foreach=False, fused=False)


def transform(optimizer, policy):
    with torch.no_grad():
        for state in optimizer.state.values():
            state['exp_avg'].mul_(policy['retain_m'])
            state['exp_avg_sq'].mul_(policy['retain_v'])
            if policy['reset_counter']:
                state['step'].zero_()


def stream_digest(batch_digests):
    return hashlib.sha256(b''.join(bytes.fromhex(x) for x in batch_digests)).hexdigest()


def train_step(model, opt, rng, batch_digests, task, global_step):
    # Delegate exact previous update rule and record the batch bytes once.
    class Recorder:
        def update(self, b):
            batch_digests.append(b.hex())
    return original.step(model, opt, rng, Recorder(), task, global_step)


def gate(model, monitor, global_step, previous):
    result = pilot.evaluate(model, monitor)
    if not math.isfinite(result[2]):
        raise FloatingPointError('nonfinite monitor loss')
    improvement = None if previous is None else (previous[2] - result[2]) / max(previous[2], 1e-12)
    enabled = (600 <= global_step <= 1500 and improvement is not None
               and improvement < .05 and result[0] / result[1] < .95)
    return dict(step=global_step, monitor=result, improvement=improvement, gate=enabled), result


def validation(model, val, ood, k):
    result = dict(step=k, val=pilot.evaluate(model, val),
                  ood=pilot.evaluate(model, ood) if ood is not None else None)
    if not all(math.isfinite(result[key][2]) for key in ('val','ood') if result[key] is not None):
        raise FloatingPointError('nonfinite validation loss')
    return result


def get_sets(phase, task):
    seeds = SPLITS[phase]
    return (pilot.sample(np.random.default_rng(seeds['monitor']), 128, task),
            pilot.sample(np.random.default_rng(seeds['val']), 512, task),
            pilot.sample(np.random.default_rng(seeds['ood_val']), 512, task, True)
            if task == 'addition' else None)


def init_model(seed, local):
    torch.manual_seed(seed)
    model = pilot.Model('A', local, 'native')
    return model, original.optimizer(model), np.random.default_rng(700000 + seed)


def check_source_lock():
    lock = json.loads(Path('protocol.json').read_text())
    assert all(sha(p) == h for p, h in lock['source_hashes'].items()), 'source changed'
    return lock


def save_weights(model):
    digest = pilot.digest(model.parameters())
    path = Path('weights') / (digest + '.pt')
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix('.pt.tmp')
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, path)
    return dict(param_digest=digest, weight_path=str(path), weight_sha256=sha(path))


def run_panel(job):
    phase, task, local, seed, policy_ids = job
    name = f'{task}_{local}_{seed}'
    pdir = Path('prefixes') / phase
    pdir.mkdir(parents=True, exist_ok=True)
    prefix_path = pdir / (name + '.pt')
    panel_path = pdir / (name + '.json')
    done_path = pdir / (name + '.complete.json')
    if done_path.exists():
        complete = json.loads(done_path.read_text())
        assert complete['policy_ids'] == list(policy_ids)
        return complete
    monitor, val, ood = get_sets(phase, task)
    m, o, rng = init_model(seed, local)
    start = time.perf_counter()
    if prefix_path.exists():
        snapshot = torch.load(prefix_path, weights_only=True)
        m.load_state_dict(snapshot['model'])
        o.load_state_dict(snapshot['optimizer'])
        rng.bit_generator.state = snapshot['rng']
    else:
        checks, curve, digests = [], [], []
        initial = pilot.digest(m.parameters())
        clips, prefix_seconds, previous, first = 0, 0., None, None
        prefix_done, prefix_attempted, prefix_failure = 0, 0, None
        try:
            for k in range(1, STEPS + 1):
                tick = time.perf_counter()
                prefix_attempted += 1
                _, cl = train_step(m, o, rng, digests, task, k)
                prefix_done = k
                prefix_seconds += time.perf_counter() - tick
                clips += cl
                if k % 300 == 0:
                    curve.append(validation(m, val, ood, k))
                    if k < STEPS:
                        tick = time.perf_counter()
                        ck, previous = gate(m, monitor, k, previous)
                        prefix_seconds += time.perf_counter() - tick
                        checks.append(ck)
                        if ck['gate']:
                            first = k
                            break
            if not all(torch.isfinite(x).all() for x in m.parameters()):
                raise FloatingPointError('nonfinite prefix parameters')
        except FloatingPointError as exc:
            prefix_failure = str(exc)
        snapshot = dict(model=m.state_dict(), optimizer=o.state_dict(),
                        rng=rng.bit_generator.state, initial=initial,
                        batch_digests=digests, checks=checks, curve=curve,
                        clips=clips, seconds=prefix_seconds, previous=previous,
                        first_trigger=first, prefix_steps=prefix_done,
                        prefix_attempted_updates=prefix_attempted, prefix_failure=prefix_failure,
                        source_hashes=check_source_lock()['source_hashes'])
        tmp = prefix_path.with_suffix('.pt.tmp')
        torch.save(snapshot, tmp)
        os.replace(tmp, prefix_path)
    assert snapshot['source_hashes'] == check_source_lock()['source_hashes']
    prefix_steps = snapshot['prefix_steps']
    write_json(panel_path, dict(phase=phase, task=task, local=local, seed=seed,
                               prefix_steps=prefix_steps, first_trigger=snapshot['first_trigger'],
                               prefix_sha256=sha(prefix_path), policy_ids=list(policy_ids)))
    rows = []
    for policy_id in policy_ids:
        path = Path('runs') / phase / f'{name}_{policy_id}.json'
        if path.exists():
            old = json.loads(path.read_text())
            if old.get('weight_path'):
                assert sha(old['weight_path']) == old['weight_sha256']
            rows.append(old)
            continue
        p = POLICY_MAP[policy_id]
        n, no, nr = init_model(seed, local)
        n.load_state_dict(copy.deepcopy(snapshot['model']))
        no.load_state_dict(copy.deepcopy(snapshot['optimizer']))
        nr.bit_generator.state = copy.deepcopy(snapshot['rng'])
        assert pilot.digest(n.parameters()) == pilot.digest(m.parameters())
        if snapshot['prefix_failure'] is None:
            for a, b in zip(m.parameters(), n.parameters()):
                for key in o.state[a]:
                    assert torch.equal(o.state[a][key], no.state[b][key]), key
        cs, cv = copy.deepcopy(snapshot['checks']), copy.deepcopy(snapshot['curve'])
        previous, digests = copy.deepcopy(snapshot['previous']), list(snapshot['batch_digests'])
        events, failure = [], snapshot['prefix_failure']
        done, clips, seconds, attempted = prefix_steps, snapshot['clips'], snapshot['seconds'], 0

        def intervene(k):
            if policy_id == BASELINE:
                return
            before = original.state_summary(no)
            weight_before = pilot.digest(n.parameters())
            transform(no, p)
            assert pilot.digest(n.parameters()) == weight_before
            events.append(dict(step=k, before=before, after=original.state_summary(no)))

        try:
            if failure is None and snapshot['first_trigger'] is not None:
                tick = time.perf_counter()
                intervene(prefix_steps)
                seconds += time.perf_counter() - tick
                for k in range(prefix_steps + 1, STEPS + 1):
                    tick = time.perf_counter()
                    attempted += 1
                    _, cl = train_step(n, no, nr, digests, task, k)
                    seconds += time.perf_counter() - tick
                    done, clips = k, clips + cl
                    if k % 300 == 0:
                        cv.append(validation(n, val, ood, k))
                        if k < STEPS:
                            tick = time.perf_counter()
                            ck, previous = gate(n, monitor, k, previous)
                            cs.append(ck)
                            if ck['gate']:
                                intervene(k)
                            seconds += time.perf_counter() - tick
            if not all(torch.isfinite(x).all() for x in n.parameters()):
                raise FloatingPointError('nonfinite final parameters')
        except FloatingPointError as exc:
            failure = str(exc)
        row = dict(phase=phase, task=task, local=local, seed=seed, **p,
                   steps=done, failure=failure, params=sum(x.numel() for x in n.parameters()),
                   initial=snapshot['initial'], stream=stream_digest(digests),
                   stream_batches=len(digests), first_trigger=snapshot['first_trigger'],
                   events=events, checks=cs, curve=cv, clips=clips, seconds=seconds,
                   prefix_steps=prefix_steps, branch_attempted_updates=attempted,
                   branch_completed_updates=done-prefix_steps)
        if failure is None:
            row.update(save_weights(n))
        write_json(path, row)
        rows.append(row)
        print('CELL', phase, task, local, seed, policy_id, done,
              cv[-1]['val'][0] if cv else '-', cv[-1]['ood'][0] if cv and ood is not None else '-',
              len(events), failure, flush=True)
    result = dict(phase=phase, task=task, local=local, seed=seed,
                  policy_ids=list(policy_ids), prefix_steps=prefix_steps,
                  first_trigger=snapshot['first_trigger'], logical_cells=len(rows),
                  logical_updates=sum(r['steps'] for r in rows),
                  physical_updates=prefix_steps+sum(r['branch_completed_updates'] for r in rows),
                  attempted_update_calls=snapshot['prefix_attempted_updates']+sum(r['branch_attempted_updates'] for r in rows),
                  failures=sum(r['failure'] is not None for r in rows),
                  panel_wall_seconds=time.perf_counter()-start)
    write_json(panel_path, result)
    write_json(done_path, result)
    return result


def preflight():
    pilot.worker()
    m, o, rng = init_model(17, 0)
    digests = []
    for k in range(1, 5):
        train_step(m, o, rng, digests, 'addition', k)
    source_state_digest = pilot.digest([value for state in o.state.values() for value in state.values()])
    results = []
    for p in POLICIES:
        n, no, nr = init_model(17, 0)
        n.load_state_dict(copy.deepcopy(m.state_dict()))
        no.load_state_dict(copy.deepcopy(o.state_dict()))
        nr.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
        before = pilot.digest(n.parameters())
        lr_before = no.param_groups[0]['lr']
        transform(no, p)
        assert pilot.digest(n.parameters()) == before
        assert no.param_groups[0]['lr'] == lr_before
        assert pilot.digest([value for state in o.state.values() for value in state.values()]) == source_state_digest
        compared = 0
        for a, b in zip(m.parameters(), n.parameters()):
            for key, factor in [('exp_avg', p['retain_m']), ('exp_avg_sq', p['retain_v'])]:
                assert torch.equal(no.state[b][key], o.state[a][key] * factor)
                compared += 1
            expected = torch.zeros_like(o.state[a]['step']) if p['reset_counter'] else o.state[a]['step']
            assert torch.equal(no.state[b]['step'], expected)
            compared += 1
        results.append(dict(**p, state_tensors_checked=compared, weights_unchanged=True))
        if p['policy_id'] == FULL_RESET:
            fresh, fo, rr = init_model(17, 0)
            fresh.load_state_dict(copy.deepcopy(m.state_dict()))
            rr.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
            a, b = list(digests), list(digests)
            train_step(n, no, nr, a, 'addition', 5)
            train_step(fresh, fo, rr, b, 'addition', 5)
            assert pilot.digest(n.parameters()) == pilot.digest(fresh.parameters())
            assert a == b
    # Verify an independent whole path agrees with a cloned shared prefix.
    m, o, rng = init_model(29, 1)
    digests = []
    for k in range(1, 9):
        train_step(m, o, rng, digests, 'addition', k)
    branch_cases = []
    for policy_id in (BASELINE, FULL_RESET, 'm025_v075_c1'):
        p = POLICY_MAP[policy_id]
        n, no, nr = init_model(29, 1)
        n.load_state_dict(copy.deepcopy(m.state_dict()))
        no.load_state_dict(copy.deepcopy(o.state_dict()))
        nr.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
        d = list(digests)
        transform(no, p)
        for k in range(9, 17):
            train_step(n, no, nr, d, 'addition', k)
        z, zo, zr = init_model(29, 1)
        zd = []
        for k in range(1, 17):
            train_step(z, zo, zr, zd, 'addition', k)
            if k == 8:
                transform(zo, p)
        assert d == zd and pilot.digest(n.parameters()) == pilot.digest(z.parameters())
        branch_cases.append(dict(policy_id=policy_id, bitwise_identical=True))
    return dict(policy_cases=results, full_reset_fresh_step_equal=True,
                branch_cases=branch_cases, physical_updates=86)


def make_protocol():
    assert not Path('protocol.json').exists(), 'protocol already exists; use --resume'
    protocol = dict(base_commit=BASE_COMMIT, grid_seeds=GRID_SEEDS,
                    confirm_seeds=CONFIRM_SEEDS, policies=POLICIES, baseline=BASELINE,
                    full_reset=FULL_RESET, steps=STEPS, splits=SPLITS,
                    monitor_n=128, validation_n=512, test_n=2048,
                    tasks=['memory', 'addition'], local_flags=[0, 1],
                    logical_discovery_cells=600, train_rng='700000+seed',
                    gate='monitor at 300,600,900,1200,1500; at600..1500 relative CE improvement<.05 and accuracy<.95',
                    model='pilot.Model(A, local, native);8 alternating attention/MLP operations; no long edges',
                    params=51424, width=32, heads=4, sequence=17, batch=16,
                    optimizer=dict(name='AdamW', lr=.001, betas=[.9,.999], eps=1e-8,
                                   weight_decay=.01, clip_norm=1., warmup=30,
                                   foreach=False, fused=False),
                    retention='At each qualifying gate multiply exp_avg by retain_m, exp_avg_sq by retain_v, optionally zero step. Weights, train RNG and global LR unchanged.',
                    selection=dict(task='addition', local=0, phase='discovery',
                                   eligible='exclude baseline; all3 cells complete and finite; mean ID accuracy >= baseline-2 percentage points; mean OOD accuracy strictly >baseline',
                                   ranking=['mean OOD correct descending','mean ID correct descending','policy_id lexicographic ascending'],
                                   no_candidate='skip confirmation and report no eligible improvement',
                                   lock='all600 discovery records audited; selection JSON frozen before confirmation training'),
                    confirmation=dict(arms='unique selected,baseline,full_reset', seeds=CONFIRM_SEEDS,
                                      test_use='only after every confirmation arm/seed completes; no test candidate selection',
                                      endpoints=['ID','OOD'], contrasts=['selected-baseline','selected-full_reset unless identical'],
                                      intervals='two-sided paired t, Bonferroni familywise .05 across4 contrasts/endpoints, or2 if selected equals full reset',
                                      pass_condition='OOD paired mean>2pp and adjusted lower>0; ID adjusted lower>-2pp; require both for each comparison',
                                      replication='paired training seed; common fixed test examples across seeds',
                                      sequential_stopping='none; fixed10 seeds; failures retained, prevent PASS'),
                    sharing='exact common deterministic prefix to first gate; no-trigger identical paths reused; logical and physical counts separate; content-addressed final weights',
                    environment=environment(),
                    source_hashes={p:sha(p) for p in ('pilot.py','factorial.py','retention.py')})
    write_json('protocol.json', protocol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['discovery','confirmation','preflight'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage == 'preflight':
        write_json('preflight.json', preflight())
        print('PREFLIGHT PASS:50 transforms,3 prefix-equivalence,1 fresh-optimizer equivalence', flush=True)
        return
    if args.stage == 'discovery' and not args.resume:
        make_protocol()
        write_json('preflight.json', preflight())
    check_source_lock()
    if args.stage == 'discovery':
        jobs = [(args.stage,t,l,s,tuple(POLICY_MAP)) for t,l,s in
                itertools.product(('addition','memory'),(0,1),GRID_SEEDS)]
    else:
        selection = json.loads(Path('selection.json').read_text())
        selected = selection['selected_policy_id']
        if selected is None:
            print('No eligible validation candidate; confirmation skipped.', flush=True)
            return
        assert selected in POLICY_MAP
        for path, digest in selection['discovery_row_hashes'].items():
            assert sha(path) == digest, path
        policy_ids = tuple(dict.fromkeys((BASELINE,FULL_RESET,selected)))
        jobs = [(args.stage,'addition',0,s,policy_ids) for s in CONFIRM_SEEDS]
        confirmation_lock = dict(selection_sha256=sha('selection.json'),
                                 protocol_sha256=sha('protocol.json'),jobs=jobs)
        if Path('confirmation_lock.json').exists():
            assert json.loads(Path('confirmation_lock.json').read_text()) == json.loads(json.dumps(confirmation_lock))
        else:
            write_json('confirmation_lock.json',confirmation_lock)
    start = time.perf_counter()
    results = []
    with mp.get_context('fork').Pool(WORKERS, initializer=pilot.worker) as pool:
        for result in pool.imap_unordered(run_panel,jobs):
            results.append(result)
            print('PANEL',len(results),len(jobs),json.dumps(result),flush=True)
    write_json(f'{args.stage}_completion.json',dict(
        panels=len(results), logical_cells=sum(r['logical_cells'] for r in results),
        logical_updates=sum(r['logical_updates'] for r in results),
        physical_updates=sum(r['physical_updates'] for r in results),
        attempted_update_calls=sum(r['attempted_update_calls'] for r in results),
        failures=sum(r['failures'] for r in results),
        invocation_wall_seconds=time.perf_counter()-start))


if __name__ == '__main__':
    main()
