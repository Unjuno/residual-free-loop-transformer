"""Descriptive, run-level diagnostics for the frozen state_gain experiment.

This script does not train, select models, alter the protocol, or treat events
within a training trajectory as independent experimental replicates. Run it
only after every protocol-listed collection and evaluation JSON exists.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ANALYSED_MODES = ('teacher', 'phase', 'state', 'shuffled')
GUARD_EPSILON = 1e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def numeric_summary(values):
    """Unweighted descriptive statistics; never a confidence interval."""
    a = np.asarray(values, dtype=np.float64)
    assert a.ndim == 1 and np.isfinite(a).all()
    if not len(a):
        return dict(n=0, mean=None, median=None, minimum=None, maximum=None,
                    q25=None, q75=None)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                minimum=float(a.min()), maximum=float(a.max()),
                q25=float(np.quantile(a, .25)), q75=float(np.quantile(a, .75)))


def feature_distribution(a):
    a = np.asarray(a, dtype=np.float64)
    assert a.ndim == 2 and len(a) and np.isfinite(a).all()
    return dict(n_events=len(a), mean=a.mean(0).tolist(),
                descriptive_sd_ddof0=a.std(0).tolist(),
                q05=np.quantile(a, .05, axis=0).tolist(),
                median=np.quantile(a, .5, axis=0).tolist(),
                q95=np.quantile(a, .95, axis=0).tolist())


def rate(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def describe_events(events, fit, feature_names):
    """Events retain their nesting inside a single run and/or phase."""
    if not events:
        return dict(n_events=0)
    x = np.asarray([e['features'] for e in events], dtype=np.float64)
    phase = np.asarray([e['phase'] for e in events], dtype=np.int64)
    center = np.asarray(fit['feature_phase_mean'], dtype=np.float64)
    scale = np.asarray(fit['feature_scale'], dtype=np.float64)
    assert x.shape == (len(events), len(feature_names))
    assert scale.shape == (len(feature_names),) and (scale > 0).all()
    assert np.isfinite(x).all() and np.isfinite(center).all()
    z = (x - center[phase]) / scale
    assert np.isfinite(z).all()
    clipped = np.abs(z) > 5.
    clip_counts = clipped.sum(0)
    order = sorted(range(len(feature_names)),
                   key=lambda j: (-int(clip_counts[j]), j))
    top = [dict(feature=feature_names[j], index=j,
                clipped_events=int(clip_counts[j]),
                event_fraction=float(clip_counts[j] / len(events)))
           for j in order if clip_counts[j] > 0]

    accepted = np.asarray([e['accepted'] for e in events], dtype=bool)
    train_delta = np.asarray([e['candidate_loss'] - e['base_loss']
                              for e in events], dtype=np.float64)
    monitor_delta = np.asarray([e['monitor_candidate'] - e['monitor_base']
                                for e in events], dtype=np.float64)
    actual_monitor_delta = np.asarray([e['monitor_actual'] - e['monitor_base']
                                       for e in events], dtype=np.float64)
    assert np.isfinite(train_delta).all() and np.isfinite(monitor_delta).all()
    # The independent batch is diagnostic only. Use the same absolute epsilon
    # for a useful descriptive comparison, not as a new acceptance rule.
    monitor_better = monitor_delta < -GUARD_EPSILON
    monitor_worse = monitor_delta > GUARD_EPSILON
    monitor_neutral = ~(monitor_better | monitor_worse)
    assert np.all(train_delta[accepted] < -GUARD_EPSILON)
    assert np.allclose(actual_monitor_delta,
                       np.where(accepted, monitor_delta, 0.), rtol=0., atol=0.)
    n = len(events)
    n_accept = int(accepted.sum())
    accept_monitor_better = int((accepted & monitor_better).sum())
    accept_monitor_worse = int((accepted & monitor_worse).sum())
    accept_monitor_neutral = int((accepted & monitor_neutral).sum())

    q0 = np.asarray([e['original_q'] for e in events], dtype=np.float64)
    q = np.asarray([e['candidate_q'] for e in events], dtype=np.float64)
    target = np.asarray([e['target_delta'] for e in events], dtype=np.float64)
    assert q.shape == q0.shape == target.shape == (n, 10)
    assert np.isfinite(q).all() and np.isfinite(q0).all()
    assert np.isfinite(target).all()
    assert np.allclose(target, np.where(accepted[:, None], q - q0, 0.),
                       rtol=0., atol=1e-14)
    q0_norm = np.linalg.norm(q0, axis=1)
    q_norm = np.linalg.norm(q, axis=1)
    before = np.asarray([e['norm_before'] for e in events], dtype=np.float64)
    after = np.asarray([e['norm_after'] for e in events], dtype=np.float64)
    assert (before > 0).all() and np.isfinite(after).all()
    assert np.max(np.abs(q0_norm - 1.)) < 1e-12
    assert np.max(q_norm) <= 1. + 1e-10
    absolute_excess = np.maximum(after - before, 0.)
    assert np.max(absolute_excess) <= 2e-5
    negative_blocks = (q < 0).sum(axis=1)
    return dict(
        n_events=n,
        feature_clip=dict(
            threshold=5., comparator='absolute standardized feature > 5',
            entries_clipped=int(clipped.sum()), entries_total=int(x.size),
            entry_fraction=float(clipped.mean()),
            events_any_clipped=int(clipped.any(1).sum()),
            event_fraction=float(clipped.any(1).mean()),
            per_feature_counts=clip_counts.astype(int).tolist(),
            per_feature_event_fraction=(clip_counts / n).tolist(),
            maximum_absolute_standardized_feature=float(np.abs(z).max()),
            ranked_clipped_features=top),
        features=dict(raw=feature_distribution(x),
                      standardized_before_clip=feature_distribution(z)),
        gate=dict(
            epsilon=GUARD_EPSILON,
            same_batch_accepted=n_accept,
            same_batch_accept_fraction=n_accept / n,
            monitor_candidate_improved=int(monitor_better.sum()),
            monitor_candidate_improvement_fraction=float(monitor_better.mean()),
            accepted_and_monitor_improved=accept_monitor_better,
            accepted_and_monitor_worse=accept_monitor_worse,
            accepted_and_monitor_neutral=accept_monitor_neutral,
            rejected_and_monitor_improved=int((~accepted & monitor_better).sum()),
            rejected_and_monitor_worse=int((~accepted & monitor_worse).sum()),
            rejected_and_monitor_neutral=int((~accepted & monitor_neutral).sum()),
            monitor_improvement_fraction_among_accepted=rate(accept_monitor_better, n_accept),
            monitor_worsening_fraction_among_accepted=rate(accept_monitor_worse, n_accept),
            train_candidate_ce_delta=numeric_summary(train_delta),
            monitor_candidate_ce_delta=numeric_summary(monitor_delta),
            monitor_candidate_ce_delta_among_accepted=numeric_summary(monitor_delta[accepted]),
            monitor_actual_ce_delta=numeric_summary(actual_monitor_delta)),
        allocation=dict(
            original_coefficient_norm=numeric_summary(q0_norm),
            candidate_coefficient_norm=numeric_summary(q_norm),
            candidate_coefficient_change_norm=numeric_summary(np.linalg.norm(q - q0, axis=1)),
            accepted_target_change_norm=numeric_summary(np.linalg.norm(target, axis=1)),
            accepted_only_coefficient_change_norm=numeric_summary(np.linalg.norm((q - q0)[accepted], axis=1)),
            actual_update_to_original_norm_ratio=numeric_summary(after / before),
            positive_absolute_norm_excess=numeric_summary(absolute_excess),
            positive_relative_norm_excess=numeric_summary(absolute_excess / before),
            candidate_negative_blocks=numeric_summary(negative_blocks),
            events_with_negative_coefficient=int((negative_blocks > 0).sum()),
            events_with_negative_coefficient_fraction=float((negative_blocks > 0).mean()),
            per_block_mean_candidate_coefficient=q.mean(0).tolist(),
            per_block_mean_candidate_change=(q - q0).mean(0).tolist(),
            per_block_mean_applied_change=target.mean(0).tolist()))


def nested_value(obj, keys):
    for key in keys:
        obj = obj[key]
    return obj


RUN_METRICS = {
    'clip_entry_fraction': ('feature_clip', 'entry_fraction'),
    'clip_event_fraction': ('feature_clip', 'event_fraction'),
    'same_batch_accept_fraction': ('gate', 'same_batch_accept_fraction'),
    'monitor_improvement_fraction_among_accepted': ('gate', 'monitor_improvement_fraction_among_accepted'),
    'monitor_worsening_fraction_among_accepted': ('gate', 'monitor_worsening_fraction_among_accepted'),
    'mean_actual_monitor_ce_delta': ('gate', 'monitor_actual_ce_delta', 'mean'),
    'mean_candidate_coefficient_change_norm': ('allocation', 'candidate_coefficient_change_norm', 'mean'),
    'mean_actual_norm_ratio': ('allocation', 'actual_update_to_original_norm_ratio', 'mean'),
}


def summarise_runs(descriptions):
    result = dict(n_runs=len(descriptions), statistics={})
    for name, keys in RUN_METRICS.items():
        vals = [nested_value(r, keys) for r in descriptions if r['n_events']]
        vals = [v for v in vals if v is not None]
        result['statistics'][name] = numeric_summary(vals)
    return result


def job_path(root, job):
    stage, task, seed, mode = job
    return root / stage / f'{task}_{seed}_{mode}.json'


def analyse(root):
    protocol = read_json(root / 'protocol.json')
    fitted = read_json(root / 'fitted.json')
    lock = read_json(root / 'evaluation_lock.json')
    assert lock['fitted_sha256'] == sha(root / 'fitted.json')
    assert lock['jobs'] == protocol['evaluation_jobs']
    for name, digest in protocol['sources'].items():
        assert sha(root / name) == digest, f'changed locked source: {name}'
    for name, digest in lock['collection_sha256'].items():
        assert sha(root / name) == digest, f'changed fitted input: {name}'
    all_jobs = protocol['collection_jobs'] + protocol['evaluation_jobs']
    missing = [str(job_path(root, job)) for job in all_jobs if not job_path(root, job).exists()]
    if missing:
        raise RuntimeError(f'Wait for all protocol jobs: {len(missing)} result JSON files missing')
    feature_names = fitted['feature_names']
    assert feature_names == protocol['features']
    phase_count = len(next(iter(fitted['models'].values()))['phase_mean'])
    expected_events = (protocol['steps'] - 1) // protocol['period'] + 1
    inputs, completed, failures, runs, raw = {}, [], [], [], []
    for job in all_jobs:
        path = job_path(root, job)
        data = read_json(path)
        stage, task, seed, mode = job
        assert [data[k] for k in ('stage', 'task', 'seed', 'mode')] == job
        inputs[str(path.relative_to(root))] = sha(path)
        status = dict(stage=stage, task=task, seed=seed, mode=mode,
                      steps=data['steps'], failure=data['failure'])
        completed.append(status)
        if data['failure'] is not None or data['steps'] != protocol['steps']:
            failures.append(status)
        if mode not in ANALYSED_MODES:
            continue
        if not data['failure'] and data['steps'] == protocol['steps']:
            assert len(data['events']) == expected_events
        fit = fitted['models'][task]
        for event in data['events']:
            assert event['monitor_base'] is not None and event['monitor_candidate'] is not None
            assert 0 <= event['phase'] < phase_count
        result = dict(**status, complete=data['failure'] is None and data['steps'] == protocol['steps'],
                      overall=describe_events(data['events'], fit, feature_names),
                      phases=[dict(phase=p, description=describe_events(
                          [e for e in data['events'] if e['phase'] == p], fit, feature_names))
                          for p in range(phase_count)])
        runs.append(result)
        raw.append((stage, task, seed, mode, data['events']))

    summaries = []
    for stage in ('collection', 'evaluation'):
        for task in fitted['models']:
            for mode in ANALYSED_MODES:
                selected = [r for r in runs if (r['stage'], r['task'], r['mode']) == (stage, task, mode)]
                if not selected:
                    continue
                summaries.append(dict(stage=stage, task=task, mode=mode,
                    complete_runs=sum(r['complete'] for r in selected),
                    overall=summarise_runs([r['overall'] for r in selected]),
                    phases=[dict(phase=p, summary=summarise_runs([r['phases'][p]['description'] for r in selected]))
                            for p in range(phase_count)]))

    # Pooled features below are distribution references, not independent
    # replications. Run-level descriptions above remain the comparison unit.
    collection_reference = {}
    for task, fit in fitted['models'].items():
        events = [e for stage, t, seed, mode, ev in raw if stage == 'collection' and t == task for e in ev]
        collection_reference[task] = dict(
            contributing_seeds=sorted({seed for stage, t, seed, mode, ev in raw if stage == 'collection' and t == task}),
            overall=describe_events(events, fit, feature_names),
            phases=[dict(phase=p, description=describe_events([e for e in events if e['phase'] == p], fit, feature_names))
                    for p in range(phase_count)])

    comparisons = []
    for r in runs:
        if r['stage'] != 'evaluation':
            continue
        reference_runs = [s for s in runs if s['stage'] == 'collection' and s['task'] == r['task']]
        phase_comparisons = []
        for p in range(phase_count):
            current = r['phases'][p]['description']
            refs = [s['phases'][p]['description'] for s in reference_runs]
            refs = [s for s in refs if s['n_events']]
            if not current['n_events'] or not refs:
                phase_comparisons.append(dict(phase=p, available=False))
                continue
            ref_clip_median = float(np.median([s['feature_clip']['entry_fraction'] for s in refs]))
            ref_mean = np.mean([s['features']['standardized_before_clip']['mean'] for s in refs], axis=0)
            current_mean = np.asarray(current['features']['standardized_before_clip']['mean'])
            phase_comparisons.append(dict(phase=p, available=True,
                reference_n_runs=len(refs), collection_run_median_clip_entry_fraction=ref_clip_median,
                evaluation_clip_entry_fraction=current['feature_clip']['entry_fraction'],
                clip_entry_fraction_minus_collection_run_median=current['feature_clip']['entry_fraction'] - ref_clip_median,
                standardized_feature_mean_difference_from_collection_run_mean=(current_mean - ref_mean).tolist(),
                standardized_mean_difference_rms=float(np.sqrt(np.mean((current_mean - ref_mean) ** 2)))))
        comparisons.append(dict(task=r['task'], seed=r['seed'], mode=r['mode'], phases=phase_comparisons))

    return dict(
        diagnostic_source_sha256=sha(Path(__file__)),
        protocol_sha256=sha(root / 'protocol.json'),
        fitted_sha256=sha(root / 'fitted.json'),
        evaluation_lock_sha256=sha(root / 'evaluation_lock.json'),
        inputs=inputs,
        declared_collection_runs=len(protocol['collection_jobs']),
        declared_evaluation_runs=len(protocol['evaluation_jobs']),
        observed_result_files=len(completed), failures=failures,
        analysed_modes=list(ANALYSED_MODES), feature_names=feature_names,
        event_threshold=GUARD_EPSILON,
        interpretation_limits=[
            'Descriptive diagnostics only; no training, selection, or stopping decisions use these results.',
            'Events and phases within a run are dependent; no pooled event confidence intervals are computed.',
            'Across-run summaries give every available run equal weight; missing accepted events have an undefined conditional rate and are explicitly omitted from that rate summary.',
            'Collection reference features combine four teacher trajectories only as a descriptive distribution, not as independent observations.',
            'Feature clipping or distribution differences do not establish the cause of accuracy differences.',
            'Independent monitoring batches are fresh samples from the training distribution, not OOD or Test data.',
            'Failure runs, if any, remain present with their completion status; incomplete-run diagnostics are descriptive and must not be interpreted as full-budget comparisons.',
            'Teacher, phase, state, and shuffled trajectories can diverge. Event rates across arms do not compare the same model states.',
        ],
        within_block_geometry=dict(
            kind='algebraic implementation property, not an empirical causal finding',
            proof=[
                'The parameter indices are partitioned into ten disjoint blocks.',
                'Within each block the candidate displacement is the original AdamW displacement multiplied by one real scalar.',
                'Scalar multiplication stays in the one-dimensional span of that block displacement.',
                'A positive scalar preserves direction, a negative scalar reverses it, and zero suppresses it.',
                'Combining altered coefficients changes the direction of the full parameter vector, but cannot create a new direction inside any block.',
                'This proves a restriction of the candidate family, not that this restriction caused any observed failure.',
            ],
            numerical_scope='The exact algebra describes the intended real-valued update. Parameter application uses FP32, with the recorded absolute update-norm tolerance 2e-5.'),
        run_level=runs, equally_weighted_run_summaries=summaries,
        fit_collection_distribution_reference=collection_reference,
        evaluation_to_collection_comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / 'diagnostics.json'
    assert not output.exists(), f'Refusing to overwrite {output}'
    result = analyse(root)
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(output=str(output), observed_result_files=result['observed_result_files'],
                          analysed_runs=len(result['run_level']), failures=len(result['failures']),
                          sha256=sha(output))))


if __name__ == '__main__':
    main()
