"""Independent record/checkpoint audit; no training or candidate selection.

The stopping rule and VJP-count formulas are reimplemented here without calling
adaptive.gradient. Final evaluations regenerate frozen data from protocol seeds.
This audit does not replay every optimizer update or certify gradient diagnostics
on pre-update states that were not separately checkpointed.
"""
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t
from torch.nn.attention import SDPBackend, sdpa_kernel

import pilot
import train_feedback as tf

EXPECTED_MODES = ('bp', 'local_exact') + tuple('k' + str(k) for k in range(9)) + (
    'adapt_010', 'adapt_003', 'hybrid_010')
COUNT_KEYS = ('input_vjps', 'parameter_vjps', 'head_vjps', 'full_bp', 'prefix_vjps')
ADAPTIVE = ('adapt_010', 'adapt_003', 'hybrid_010')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def close(a, b, rel=2e-12, absolute=1e-14):
    return math.isclose(a, b, rel_tol=rel, abs_tol=absolute)


def verify_step(row, mode, step):
    assert row['mode'] == mode and row['step'] == step, (mode, step, 'identity')
    assert finite(row['loss']) and finite(row['unclipped_grad_norm'])
    assert row['unclipped_grad_norm'] >= 0
    rounds = row['rounds']
    ratios = row['ratios']
    assert type(rounds) is int
    assert len(ratios) == (0 if mode.startswith('k') else rounds)
    assert all(finite(v) and v >= 0 for v in ratios)
    prefix = 0
    if mode == 'bp':
        assert rounds == 0 and row['stop'] == 'full_bp'
        expected = dict(input_vjps=0, parameter_vjps=0, head_vjps=0, full_bp=1, prefix_vjps=0)
    else:
        if mode == 'local_exact':
            assert rounds == 0 and row['stop'] == 'local_exact'
            prefix = 8
        elif mode.startswith('k'):
            assert rounds == int(mode[1:]) and row['stop'] == 'fixed'
        else:
            assert mode in ADAPTIVE
            threshold = .03 if mode == 'adapt_003' else .1
            maximum = 4 if mode == 'hybrid_010' else 8
            assert 2 <= rounds <= maximum
            crossings = [k for k, ratio in enumerate(ratios, 1) if k >= 2 and ratio <= threshold]
            if crossings:
                assert crossings[0] == rounds and row['stop'] == 'threshold', (mode, step, 'first crossing')
            else:
                assert rounds == maximum
                if mode == 'hybrid_010':
                    assert row['stop'] == 'exact_prefix_fallback'
                    prefix = 8 - rounds
                else:
                    assert row['stop'] == 'exact_depth'
        expected = dict(input_vjps=rounds * (17-rounds) // 2 + prefix,
                        parameter_vjps=9, head_vjps=1, full_bp=0,
                        prefix_vjps=prefix)
    assert all(row[k] == expected[k] for k in COUNT_KEYS), (mode, step, expected, row)
    return expected


def verify_diagnostic(diagnostic, trace, expected_hash):
    assert diagnostic['batch_sha'] == expected_hash
    assert diagnostic['reference_loss'] == trace['loss']
    assert all(finite(diagnostic[key]) for key in
               ('reference_norm', 'approximate_norm', 'absolute_error',
                'relative_error', 'cosine', 'max_block_relative_error'))
    assert diagnostic['reference_norm'] >= 0 and diagnostic['approximate_norm'] >= 0
    assert diagnostic['absolute_error'] >= 0 and diagnostic['relative_error'] >= 0
    assert -1.000001 <= diagnostic['cosine'] <= 1.000001
    assert close(diagnostic['relative_error'], diagnostic['absolute_error'] / max(diagnostic['reference_norm'], 1e-30))
    assert len(diagnostic['blocks']) == 10
    for block in diagnostic['blocks']:
        assert all(finite(v) and v >= 0 for v in block.values())
        assert close(block['relative_error'], block['absolute_error'] / max(block['reference_norm'], 1e-30))
    assert diagnostic['max_block_relative_error'] == max(block['relative_error'] for block in diagnostic['blocks'])
    # Norms were summed in slightly different grouping orders.
    assert close(diagnostic['reference_norm']**2, sum(b['reference_norm']**2 for b in diagnostic['blocks']), rel=1e-11)
    assert close(diagnostic['absolute_error']**2, sum(b['absolute_error']**2 for b in diagnostic['blocks']), rel=1e-11)


def interval(differences, coverage=.95):
    count = len(differences)
    mean = statistics.mean(differences)
    sd = statistics.stdev(differences)
    standard_uncertainty = sd / math.sqrt(count)
    multiplier = float(student_t.ppf((1 + coverage) / 2, count - 1))
    half_width = multiplier * standard_uncertainty
    return dict(n=count, mean_pp=mean, per_seed_pp=differences,
                standard_uncertainty_pp=standard_uncertainty,
                coverage=coverage, t_multiplier=multiplier,
                interval_pp=[mean-half_width, mean+half_width],
                wins=sum(d > 0 for d in differences),
                ties=sum(d == 0 for d in differences),
                losses=sum(d < 0 for d in differences))


def main():
    pilot.worker()
    root = Path('.')
    protocol = json.loads((root/'protocol.json').read_text())
    completion = json.loads((root/'completion.json').read_text())
    assert tuple(protocol['modes']) == EXPECTED_MODES
    assert protocol['steps'] == 1800 and protocol['batch'] == 16 and protocol['width'] == 32
    assert protocol['eval_size'] == 512 and protocol['checks'] == [300,600,900,1200,1500,1800]
    assert len(protocol['seeds']['addition']) == 6 and len(protocol['seeds']['memory']) == 2
    assert completion['protocol_sha256'] == sha('protocol.json')
    assert all(sha(name) == digest for name,digest in protocol['sources'].items())
    assert json.loads(Path('preflight.json').read_text())['passed'] is True
    jobs = [tuple(job) for job in protocol['jobs']]
    expected_jobs = {(task, seed, mode) for task,seeds in protocol['seeds'].items()
                     for seed in seeds for mode in EXPECTED_MODES}
    assert len(jobs) == len(set(jobs)) == len(expected_jobs) == completion['jobs'] == 112
    assert set(jobs) == expected_jobs
    expected_paths = {f'{task}_{seed}_{mode}.json' for task,seed,mode in jobs}
    assert {p.name for p in Path('runs').glob('*.json')} == expected_paths
    assert not list(Path('runs').glob('*.failure.txt'))
    steps = protocol['steps']
    checks = protocol['checks']
    streams, batch_hashes, initial_digests, validation = {}, {}, {}, {}
    for task,seeds in protocol['seeds'].items():
        val = pilot.sample(np.random.default_rng(protocol['val']), protocol['eval_size'], task)
        ood = pilot.sample(np.random.default_rng(protocol['ood']), protocol['eval_size'], task, True) if task == 'addition' else None
        validation[task] = (val, ood)
        for seed in seeds:
            rng = np.random.default_rng(700000 + seed)
            chain = hashlib.sha256()
            for step in range(1, steps + 1):
                batch = pilot.sample(rng, protocol['batch'], task)
                digest = pilot.digest(batch)
                chain.update(bytes.fromhex(digest))
                if step in checks:
                    batch_hashes[task,seed,step] = digest
            streams[task,seed] = chain.hexdigest()
            if seed not in initial_digests:
                model,_,parameters,_ = tf.setup(seed)
                initial_digests[seed] = pilot.digest(parameters)
    lookup, metrics_recomputed, diagnostic_records = {}, 0, 0
    snapshot_sha256 = {}
    with sdpa_kernel(SDPBackend.MATH):
        for task,seed,mode in jobs:
            path = root/'runs'/f'{task}_{seed}_{mode}.json'
            record = json.loads(path.read_text())
            assert (record['task'], record['seed'], record['mode']) == (task,seed,mode)
            assert record['steps'] == steps and record['failure'] is None and record['params'] == 51424
            assert record['initial'] == initial_digests[seed]
            assert record['stream'] == streams[task,seed]
            assert record['weights_sha256'] == sha(path.with_suffix('.pt'))
            assert len(record['trace']) == steps
            assert all(finite(record[k]) and record[k] >= 0 for k in ('seconds','diagnostic_seconds','wall_seconds'))
            recalculated_counts = Counter()
            for step, trace in enumerate(record['trace'], 1):
                recalculated_counts.update(verify_step(trace, mode, step))
            assert record['counts'] == dict(recalculated_counts), (path, 'counts')
            assert len(record['diagnostics']) == record['diagnostic_bp'] == len(checks)
            assert [d['step'] for d in record['diagnostics']] == checks
            for diagnostic in record['diagnostics']:
                step = diagnostic['step']
                verify_diagnostic(diagnostic, record['trace'][step-1], batch_hashes[task,seed,step])
                diagnostic_records += 1
            assert [point['step'] for point in record['curve']] == checks
            val, ood = validation[task]
            assert record['val_sha'] == pilot.digest(val)
            assert record['ood_sha'] == (pilot.digest(ood) if ood is not None else None)
            model,_,parameters,_ = tf.setup(seed)
            state = torch.load(path.with_suffix('.pt'), weights_only=True, map_location='cpu')
            model.load_state_dict(state)
            for key,batch in [('val',val)] + ([('ood',ood)] if ood is not None else []):
                actual = pilot.evaluate(model, batch)
                assert actual == record['curve'][-1][key], (path, key, actual, record['curve'][-1][key])
                metrics_recomputed += 1
            if ood is None:
                assert all(point['ood'] is None for point in record['curve'])
            if mode == 'bp':
                for step in (0,300,900,1800):
                    snapshot = root/'snapshots'/f'{task}_{seed}_{step}.pt'
                    saved = torch.load(snapshot, weights_only=True, map_location='cpu')
                    snapshot_sha256[str(snapshot)] = sha(snapshot)
                    assert saved.keys() == state.keys()
                    assert all(torch.isfinite(v).all() for v in saved.values())
                    if step == 0:
                        model.load_state_dict(saved)
                        assert pilot.digest(parameters) == initial_digests[seed]
                    elif step == steps:
                        assert all(torch.equal(saved[key], state[key]) for key in state)
            lookup[task,seed,mode] = record
    assert metrics_recomputed == 196 and diagnostic_records == 672
    assert len(snapshot_sha256) == len(list(Path('snapshots').glob('*.pt'))) == 32
    exact_control_equivalence = []
    # Equality is recorded, not required: mathematically exact controls may differ
    # by floating-point summation order in another implementation/environment.
    for task,seeds in protocol['seeds'].items():
        for seed in seeds:
            reference = torch.load(Path('runs')/f'{task}_{seed}_bp.pt', weights_only=True, map_location='cpu')
            names = [key for key,value in reference.items() if value.is_floating_point()]
            reference_norm = math.sqrt(sum(float(reference[key].double().square().sum()) for key in names))
            for mode in ('local_exact', 'k8'):
                candidate = torch.load(Path('runs')/f'{task}_{seed}_{mode}.pt', weights_only=True, map_location='cpu')
                assert candidate.keys() == reference.keys()
                differences = [candidate[key].double()-reference[key].double() for key in names]
                absolute_error = math.sqrt(sum(float(delta.square().sum()) for delta in differences))
                exact_control_equivalence.append(dict(task=task, seed=seed, mode=mode,
                    all_state_tensors_bitwise_equal=all(torch.equal(candidate[key], reference[key]) for key in reference),
                    parameter_absolute_error=absolute_error,
                    parameter_relative_error=absolute_error/max(reference_norm,1e-30),
                    parameter_max_absolute_error=max(float(delta.abs().max()) for delta in differences)))
    totals = {key:sum(r['counts'][key] for r in lookup.values()) for key in COUNT_KEYS}
    audit = dict(passed=True, completed=len(lookup), main_updates=sum(r['steps'] for r in lookup.values()),
                 final_checkpoints_hash_verified=len(lookup), unique_initializations_verified=len(initial_digests),
                 unique_training_streams_regenerated=len(streams), final_metrics_recomputed=metrics_recomputed,
                 step_stop_records_verified=sum(len(r['trace']) for r in lookup.values()),
                 main_counts=totals, main_local_vjp_calls=totals['input_vjps']+totals['parameter_vjps']+totals['head_vjps'],
                 diagnostic_bp_calls=diagnostic_records, diagnostic_batch_hashes_regenerated=len(batch_hashes),
                 snapshot_hashes_recorded=len(snapshot_sha256), snapshot_initial_values_verified=8,
                 snapshot_final_values_verified=8, protocol_sha256=sha('protocol.json'), audit_source_sha256=sha(__file__),
                 test_evaluations=0, exact_control_pairs=len(exact_control_equivalence),
                 exact_control_pairs_bitwise_equal=sum(r['all_state_tensors_bitwise_equal'] for r in exact_control_equivalence),
                 limitations=['No complete optimizer-trajectory replay.',
                              'Intermediate BP snapshots are hashed now; their full earlier trajectories are not replayed.',
                              'Saved gradient-error arithmetic and batch identities checked; pre-update gradients are not independently recomputed from unavailable checkpoints.',
                              'Main counts exclude preflight, frozen diagnostics and isolated timing; separate diagnostic BP counted explicitly.',
                              'No exact or semantic train/evaluation overlap audit.'])
    stats, diagnostic_stats, contrasts = [], [], []
    def percent(record, key):
        point = record['curve'][-1][key]
        return 100 * point[0] / point[1]
    for task,seeds in protocol['seeds'].items():
        metric = 'ood' if task == 'addition' else 'val'
        for mode in EXPECTED_MODES:
            records = [lookup[task,seed,mode] for seed in seeds]
            times = [r['seconds'] for r in records]
            traces = [t for r in records for t in r['trace']]
            round_histogram = Counter(str(t['rounds']) for t in traces)
            stop_histogram = Counter(t['stop'] for t in traces)
            count = {key:sum(r['counts'][key] for r in records) for key in COUNT_KEYS}
            stats.append(dict(task=task, mode=mode, seeds=seeds,
                              id_counts=[r['curve'][-1]['val'][0] for r in records],
                              id_mean_percent=statistics.mean(percent(r,'val') for r in records),
                              id_median_percent=statistics.median(percent(r,'val') for r in records),
                              id_range_percent=[min(percent(r,'val') for r in records),max(percent(r,'val') for r in records)],
                              ood_counts=[r['curve'][-1]['ood'][0] for r in records] if task == 'addition' else None,
                              ood_mean_percent=statistics.mean(percent(r,'ood') for r in records) if task == 'addition' else None,
                              ood_median_percent=statistics.median(percent(r,'ood') for r in records) if task == 'addition' else None,
                              ood_range_percent=[min(percent(r,'ood') for r in records),max(percent(r,'ood') for r in records)] if task == 'addition' else None,
                              training_seconds_median=statistics.median(times), training_seconds_range=[min(times),max(times)],
                              rounds_mean=statistics.mean(t['rounds'] for t in traces),
                              round_histogram=dict(sorted(round_histogram.items())), stop_histogram=dict(stop_histogram), counts=count,
                              early_threshold_stop_steps=sum(t['stop']=='threshold' and t['rounds']<8 for t in traces),
                              threshold_at_exact_depth_steps=sum(t['stop']=='threshold' and t['rounds']==8 for t in traces),
                              exact_depth_or_fallback_steps=sum(t['rounds']==8 or t['stop']=='exact_prefix_fallback' for t in traces),
                              exact_gradient_steps=sum(mode in ('bp','local_exact') or t['rounds']==8 or t['stop']=='exact_prefix_fallback' for t in traces),
                              local_vjp_calls_per_update=(count['input_vjps']+count['parameter_vjps']+count['head_vjps'])/len(traces)))
            ds = [d for r in records for d in r['diagnostics']]
            threshold_records = [(d, r['trace'][d['step']-1]) for r in records for d in r['diagnostics'] if r['trace'][d['step']-1]['stop']=='threshold']
            early_threshold_records = [(d,t) for d,t in threshold_records if t['rounds']<8]
            tolerance = .03 if mode == 'adapt_003' else .1
            diagnostic_stats.append(dict(task=task, mode=mode, count=len(ds),
                                         relative_error_median=statistics.median(d['relative_error'] for d in ds),
                                         relative_error_range=[min(d['relative_error'] for d in ds),max(d['relative_error'] for d in ds)],
                                         cosine_median=statistics.median(d['cosine'] for d in ds),
                                         max_block_relative_error=max(d['max_block_relative_error'] for d in ds),
                                         threshold_stop_diagnostics=len(threshold_records),
                                         threshold_stop_gradient_error_exceeds_tolerance=sum(d['relative_error']>tolerance for d,_ in threshold_records),
                                         early_threshold_stop_diagnostics=len(early_threshold_records),
                                         early_threshold_stop_gradient_error_exceeds_tolerance=sum(d['relative_error']>tolerance for d,_ in early_threshold_records),
                                         threshold_at_exact_depth_diagnostics=len(threshold_records)-len(early_threshold_records),
                                         exact_error_above_preflight_tolerance=sum(d['relative_error']>2e-5 for d,t in [(d,r['trace'][d['step']-1]) for r in records for d in r['diagnostics']] if mode in ('bp','local_exact','k8') or t['stop'] in ('exact_depth','exact_prefix_fallback'))))
        pairs = [(mode,'bp') for mode in EXPECTED_MODES if mode != 'bp']
        pairs += [(mode,ref) for mode in ADAPTIVE for ref in ('k2','k4','local_exact')]
        for mode,reference in pairs:
            primary = task == 'addition' and mode in ADAPTIVE and reference == 'bp'
            coverage = 1-.05/3 if primary else .95
            diffs = [percent(lookup[task,seed,mode],metric)-percent(lookup[task,seed,reference],metric) for seed in seeds]
            result = interval(diffs,coverage)
            result.update(task=task, mode=mode, reference=reference, metric=metric,
                          primary=primary, multiplicity='Bonferroni 3 simultaneous 95%' if primary else 'unadjusted exploratory')
            if primary:
                lower,upper = result['interval_pp']
                result['quality_gate'] = 'PASS' if lower > -2 else 'FAIL' if upper < -2 else 'UNCERTAIN'
            contrasts.append(result)
    audit['early_threshold_stop_steps_total'] = sum(s['early_threshold_stop_steps'] for s in stats)
    audit['threshold_at_exact_depth_steps_total'] = sum(s['threshold_at_exact_depth_steps'] for s in stats)
    audit['exact_gradient_steps_total'] = sum(s['exact_gradient_steps'] for s in stats)
    summary = dict(audit=audit, stats=stats, contrasts=contrasts, diagnostics=diagnostic_stats,
                   source_hashes=protocol['sources'], snapshot_sha256=snapshot_sha256,
                   exact_control_equivalence=exact_control_equivalence,
                   timings_note='Concurrent training durations exclude exact-gradient diagnostics, data generation, evaluation and checkpoint IO. Clock uncontrolled; not a controlled end-to-end speed claim.',
                   adoption_note='Quality gate is only one preregistered-local exploration condition. Isolated timing gate is separate; no independent confirmation or Test.')
    Path('audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with Path('counts.tsv').open('w') as out:
        out.write('task\tmode\tseeds\tid_correct_512\tood_correct_512\tid_mean_percent\tood_mean_percent\tmedian_seconds\tmin_seconds\tmax_seconds\tmean_rounds\tinput_vjps\tparameter_vjps\thead_vjps\tfull_bp\tprefix_vjps\n')
        for s in stats:
            cells = [s['task'],s['mode'],','.join(map(str,s['seeds'])),','.join(map(str,s['id_counts'])),
                     ','.join(map(str,s['ood_counts'])) if s['ood_counts'] else '-',
                     s['id_mean_percent'],s['ood_mean_percent'],s['training_seconds_median'],
                     *s['training_seconds_range'],s['rounds_mean'],*(s['counts'][k] for k in COUNT_KEYS)]
            out.write('\t'.join(str(x) for x in cells)+'\n')
    print(json.dumps(audit,indent=2))
    print(json.dumps([r for r in contrasts if r['primary']],indent=2))


if __name__ == '__main__':
    main()
