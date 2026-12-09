"""Locked frozen-state, single-process gradient timing; never trains a model.

Run only after experiment.py and audit.py have completed and are idle. There are
2072 warmup/measured gradient calls and 60 separate numerical-comparison calls.
Wall-clock timings exclude hashes, summaries, optimizer updates, and the separate
BP comparison. All raw timings and randomized repeat orders are retained.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import adaptive as ad
import experiment as ex
import pilot
import train_feedback as tf


ROOT = Path(__file__).resolve().parent
TASKS = ('memory', 'addition')
SEED = 2026122500
STATES = tuple((task, step) for task in TASKS for step in (0, 1800))
WARMUPS, REPEATS, CALLS = 2, 7, 5
BATCH_SEED, ORDER_SEED = 2513, 2514
COUNT_KEYS = ('input_vjps', 'parameter_vjps', 'head_vjps', 'full_bp', 'prefix_vjps')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_digest(model):
    """Hash every state_dict tensor, including the attention-mask buffer."""
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode('utf-8') + b'\0')
        h.update(str(tensor.dtype).encode('ascii') + b'\0')
        h.update(json.dumps(list(tensor.shape)).encode('ascii') + b'\0')
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def empty_counts():
    return {'gradient_calls': 0, **{key: 0 for key in COUNT_KEYS}}


def add_counts(total, stats):
    total['gradient_calls'] += 1
    for key in COUNT_KEYS:
        total[key] += int(stats[key])


def merge_counts(parts):
    parts = list(parts)
    return {key: sum(part[key] for part in parts) for key in empty_counts()}


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    assert a.size and np.isfinite(a).all()
    return {'n': int(a.size), 'median': float(np.median(a)),
            'minimum': float(a.min()), 'maximum': float(a.max()),
            'mean': float(a.mean())}


def ensure_quiescent():
    """Reject known experiment/audit/preflight processes in this directory.

    This check cannot certify absence of unrelated machine contention. Its scope
    and any unreadable process records are retained in the output.
    """
    active, unreadable = [], []
    for proc in Path('/proc').glob('[0-9]*'):
        if int(proc.name) == os.getpid():
            continue
        try:
            argv = [s.decode('utf-8', errors='replace')
                    for s in (proc / 'cmdline').read_bytes().split(b'\0') if s]
            if not argv or not Path(argv[0]).name.startswith('python'):
                continue
            cwd = (proc / 'cwd').resolve(strict=True)
            for argument in argv[1:]:
                if Path(argument).name not in ('experiment.py', 'audit.py', 'preflight.py'):
                    continue
                source = Path(argument) if Path(argument).is_absolute() else cwd / argument
                if source.resolve().parent == ROOT:
                    active.append({'pid': int(proc.name), 'script': source.name})
                    break
        except FileNotFoundError:
            continue
        except PermissionError:
            unreadable.append(int(proc.name))
    assert not active, f'Training/audit/preflight processes still active: {active}'
    return {'active_matching_processes': active, 'unreadable_process_ids': unreadable,
            'scope': 'Python experiment.py/audit.py/preflight.py in experiment directory; unrelated contention not ruled out'}


def validate_inputs():
    assert len(ad.MODES) == 14
    lock = json.loads(Path('protocol.json').read_text())
    timing_lock = json.loads(Path('timing_protocol.json').read_text())
    assert timing_lock['main_protocol_sha256'] == sha('protocol.json')
    for file, expected in timing_lock['source_sha256'].items():
        assert sha(file) == expected, f'Timing source changed: {file}'
    assert tuple(lock['modes']) == ad.MODES
    assert lock['steps'] == 1800 and lock['batch'] == 16
    for file, expected in lock['sources'].items():
        assert sha(file) == expected, f'Locked source changed: {file}'
    completed = json.loads(Path('completion.json').read_text())
    assert completed['jobs'] == len(lock['jobs']) == 112
    assert completed['protocol_sha256'] == sha('protocol.json')
    for task, seed, mode in lock['jobs']:
        path = Path('runs') / f'{task}_{seed}_{mode}.json'
        row = json.loads(path.read_text())
        assert row['steps'] == 1800 and row['failure'] is None, path
    # The root agent runs this script only after the complete audit has passed.
    # Keep the full audit receipt without guessing a future report's schema.
    audit = json.loads(Path('audit.json').read_text())
    if 'passed' in audit:
        assert audit['passed'] is True
    if 'failure' in audit:
        assert audit['failure'] is None
    for task, step in STATES:
        assert (Path('snapshots') / f'{task}_{SEED}_{step}.pt').is_file()
    return lock, {'protocol_sha256': sha('protocol.json'),
                  'timing_protocol_sha256': sha('timing_protocol.json'),
                  'completion_sha256': sha('completion.json'),
                  'audit_sha256': sha('audit.json'),
                  'quiescence': ensure_quiescent()}


def timed_gradient(model, batch, params, groups, mode):
    # Start/stop overhead is included uniformly. CUDA synchronization is neither
    # needed nor used: all parameters and operations are on CPU.
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    logits, loss, grads, stats = ad.gradient(model, batch, params, groups, mode)
    cpu_stop = time.process_time_ns()
    wall_stop = time.perf_counter_ns()
    assert math.isfinite(loss)
    del logits, grads
    return {'wall_seconds': (wall_stop - wall_start) / 1e9,
            'process_seconds': (cpu_stop - cpu_start) / 1e9,
            'loss': loss, 'gradient_stats': stats}


def summarize_state(state):
    outputs = {}
    repeats = state['repeats']
    for mode in ad.MODES:
        calls = [row for repeat in repeats for row in repeat['modes'][mode]['calls']]
        wall_ratios, process_ratios = [], []
        for repeat in repeats:
            selected = repeat['modes'][mode]
            reference = repeat['modes']['bp']
            selected_wall = sum(r['wall_seconds'] for r in selected['calls']) / CALLS
            baseline_wall = sum(r['wall_seconds'] for r in reference['calls']) / CALLS
            selected_cpu = sum(r['process_seconds'] for r in selected['calls']) / CALLS
            baseline_cpu = sum(r['process_seconds'] for r in reference['calls']) / CALLS
            wall_ratios.append(selected_wall / baseline_wall)
            process_ratios.append(selected_cpu / baseline_cpu)
        row = {'per_call_wall_seconds': summarize([x['wall_seconds'] for x in calls]),
               'per_call_process_seconds': summarize([x['process_seconds'] for x in calls]),
               'paired_repeat_wall_ratios_vs_bp': wall_ratios,
               'paired_repeat_process_ratios_vs_bp': process_ratios,
               'paired_repeat_wall_ratio_summary': summarize(wall_ratios),
               'paired_repeat_process_ratio_summary': summarize(process_ratios)}
        outputs[mode] = row
    bp_median = outputs['bp']['per_call_wall_seconds']['median']
    for row in outputs.values():
        row['ratio_of_per_call_wall_medians_vs_bp'] = row['per_call_wall_seconds']['median'] / bp_median
    return outputs


def measure_state(task, step, order_rng, progress):
    checkpoint = Path('snapshots') / f'{task}_{SEED}_{step}.pt'
    model, names, params, groups = tf.setup(SEED)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in params)
    batch = pilot.sample(np.random.default_rng(BATCH_SEED), 16, task)
    state_hash = state_digest(model)
    parameter_hash = pilot.digest(params)
    batch_hash = pilot.digest(batch)
    state = {'task': task, 'seed': SEED, 'step': step,
             'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
             'state_dict_sha256_before': state_hash, 'parameters_sha256_before': parameter_hash,
             'batch_sha256': batch_hash, 'batch_seed': BATCH_SEED,
             'parameters': sum(p.numel() for p in params),
             'warmups': [], 'warmup_order': list(ad.MODES), 'repeats': [],
             'numerical_comparisons': {},
             'counts': {phase: empty_counts() for phase in ('warmup', 'measured', 'numerical')}}

    def check_fixed():
        assert state_digest(model) == state_hash, 'Model state changed during frozen timing'
        assert pilot.digest(batch) == batch_hash, 'Diagnostic batch changed'
        assert all(p.grad is None for p in params), 'Parameter .grad unexpectedly populated'

    for mode in ad.MODES:
        rows = []
        for _ in range(WARMUPS):
            row = timed_gradient(model, batch, params, groups, mode)
            add_counts(state['counts']['warmup'], row['gradient_stats'])
            rows.append(row)
        check_fixed()
        state['warmups'].append({'mode': mode, 'calls': rows})
        progress.write(json.dumps({'task': task, 'step': step, 'phase': 'warmup', 'mode': mode, 'calls': rows}, allow_nan=False) + '\n')
        progress.flush()
    for repeat in range(REPEATS):
        order = [str(mode) for mode in order_rng.permutation(ad.MODES)]
        part = {'repeat': repeat, 'order': order, 'modes': {}}
        for mode in order:
            rows = []
            for _ in range(CALLS):
                row = timed_gradient(model, batch, params, groups, mode)
                add_counts(state['counts']['measured'], row['gradient_stats'])
                rows.append(row)
            check_fixed()
            part['modes'][mode] = {'calls': rows}
            progress.write(json.dumps({'task': task, 'step': step, 'phase': 'mode_repeat', 'repeat': repeat,
                                       'order': order, 'mode': mode, 'calls': rows}, allow_nan=False) + '\n')
            progress.flush()
        state['repeats'].append(part)
        progress.write(json.dumps({'task': task, 'step': step, 'phase': 'repeat', 'data': part}, allow_nan=False) + '\n')
        progress.flush()

    # Explicitly separate from timing: one BP reference plus one call per mode.
    reference_z, reference_loss, reference_g, reference_stats = ad.gradient(model, batch, params, groups, 'bp')
    add_counts(state['counts']['numerical'], reference_stats)
    state['numerical_reference'] = {'loss': reference_loss, 'gradient_stats': reference_stats}
    for mode in ad.MODES:
        z, loss, gs, stats = ad.gradient(model, batch, params, groups, mode)
        add_counts(state['counts']['numerical'], stats)
        assert torch.equal(z, reference_z), f'Forward disagreement: {task} {step} {mode}'
        assert loss == reference_loss
        errors = ad.error_metrics(gs, reference_g, groups)
        state['numerical_comparisons'][mode] = {'loss': loss, 'forward_equal': True,
                                                'gradient_stats': stats, **errors}
        check_fixed()
        del z, gs
    del reference_z, reference_g
    check_fixed()
    state['state_dict_sha256_after'] = state_digest(model)
    state['parameters_sha256_after'] = pilot.digest(params)
    state['checkpoint_sha256_after'] = sha(checkpoint)
    assert state['checkpoint_sha256_after'] == state['checkpoint_sha256']
    state['summary'] = summarize_state(state)
    state['counts']['all'] = merge_counts(state['counts'][phase] for phase in ('warmup', 'measured', 'numerical'))
    assert state['counts']['warmup']['gradient_calls'] == 28
    assert state['counts']['measured']['gradient_calls'] == 490
    assert state['counts']['numerical']['gradient_calls'] == 15
    progress.write(json.dumps({'task': task, 'step': step, 'phase': 'completed_state', 'data': state}, allow_nan=False) + '\n')
    progress.flush()
    print(task, step, 'complete', json.dumps(state['counts']), flush=True)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='timing.json')
    args = parser.parse_args()
    os.chdir(ROOT)
    output = Path(args.output)
    progress_path = output.with_suffix('.progress.jsonl')
    failure_path = output.with_suffix('.failure.json')
    assert not any(path.exists() for path in (output, progress_path, failure_path)), 'Do not overwrite an earlier timing attempt'
    pilot.worker()
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    lock, inputs = validate_inputs()
    started = time.perf_counter()
    quota_path = Path('/sys/fs/cgroup/cpu.max')
    result = {'protocol_sha256': inputs['protocol_sha256'],
              'timing_protocol_sha256': inputs['timing_protocol_sha256'], 'input_audit': inputs,
              'source_sha256': {**lock['sources'], 'timing.py': sha(__file__)},
              'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
              'cpu': next((line.strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                           if line.startswith('model name')), 'unknown'),
              'visible_cpus': os.cpu_count(), 'affinity_cpus': len(os.sched_getaffinity(0)),
              'cpu_quota': quota_path.read_text().strip() if quota_path.exists() else 'not exposed',
              'clock': 'not fixed/measured', 'batch_size': 16, 'threads': 1, 'interop_threads': 1,
              'backend': 'CPU FP32, math SDPA, deterministic; norm reductions FP64',
              'timing_scope': 'Gradient build/forward/local or full reverse/stop costs; no optimizer. Hashes, summaries and separate numerical BP references excluded.',
              'state_order': [list(state) for state in STATES], 'modes': list(ad.MODES),
              'warmups_per_mode_state': WARMUPS, 'repeats': REPEATS, 'calls_per_mode_repeat': CALLS,
              'order_seed': ORDER_SEED, 'batch_seed': BATCH_SEED,
              'ratio_definition': 'Within each state/repeat: mean of5 mode wall times / mean of5 BP wall times. Timing gate uses median of7 paired ratios, <=0.90 on each of4 states.',
              'limitations': 'Single process and known experiment processes idle; unrelated host contention is not excluded. CPU clock is uncontrolled. Frozen-gradient timing is not end-to-end training or GPU throughput.',
              'counts_note': 'prefix_vjps is a subset of input_vjps, not an additional cost. Warmup/measured/numerical calls are counted separately. Numerical calls are1 BP reference plus14 mode calls per state.',
              'states': [], 'complete': False}
    try:
        with progress_path.open('x') as progress, sdpa_kernel(SDPBackend.MATH):
            progress.write(json.dumps({'phase': 'metadata', 'data': result}, allow_nan=False) + '\n')
            progress.flush()
            order_rng = np.random.default_rng(ORDER_SEED)
            for task, step in STATES:
                ensure_quiescent()
                result['states'].append(measure_state(task, step, order_rng, progress))
        result['counts'] = {phase: merge_counts(state['counts'][phase] for state in result['states'])
                            for phase in ('warmup', 'measured', 'numerical', 'all')}
        assert result['counts']['warmup']['gradient_calls'] == 112
        assert result['counts']['measured']['gradient_calls'] == 1960
        assert result['counts']['numerical']['gradient_calls'] == 60
        assert result['counts']['all']['gradient_calls'] == 2132
        result['timing_gate'] = {}
        for mode in ad.MODES:
            ratios = [state['summary'][mode]['paired_repeat_wall_ratio_summary']['median']
                      for state in result['states']]
            result['timing_gate'][mode] = {'four_state_median_paired_ratios': ratios,
                                           'all_four_le_090': all(r <= .90 for r in ratios)}
        result['ending_quiescence'] = ensure_quiescent()
        result['wall_seconds_including_validation_and_io'] = time.perf_counter() - started
        result['complete'] = True
        with output.open('x') as handle:
            handle.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print('saved', str(output), sha(output), flush=True)
    except BaseException as error:
        result.update(failure=repr(error), traceback=traceback.format_exc(),
                      wall_seconds_including_validation_and_io=time.perf_counter() - started)
        with failure_path.open('x') as handle:
            handle.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        raise


if __name__ == '__main__':
    main()
