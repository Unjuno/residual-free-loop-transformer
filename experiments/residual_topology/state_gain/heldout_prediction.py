"""Frozen-predictor errors on independent evaluation teacher trajectories.

Posthoc descriptive diagnostic only: no fitting, training, model selection,
new labels, or candidate changes. The comparison unit is an entire seed run.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


MODES = ('phase', 'state', 'shuffled')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    assert a.ndim == 1 and np.isfinite(a).all() and len(a)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                minimum=float(a.min()), maximum=float(a.max()))


def project(v):
    return v / max(1., float(np.linalg.norm(v)))


def predict(fit, mode, phase, x):
    delta = np.asarray(fit['phase_mean'], dtype=np.float64)[phase].copy()
    if mode != 'phase':
        center = np.asarray(fit['feature_phase_mean'], dtype=np.float64)[phase]
        scale = np.asarray(fit['feature_scale'], dtype=np.float64)
        assert (scale > 0).all()
        standardized = np.clip((x - center) / scale, -5., 5.)
        delta += standardized @ np.asarray(fit[mode + '_weights'], dtype=np.float64)
    return delta


def reduction(candidate, baseline):
    return None if baseline == 0. else 100. * (baseline - candidate) / baseline


def analyse(root):
    protocol = read(root / 'protocol.json')
    fitted = read(root / 'fitted.json')
    lock = read(root / 'evaluation_lock.json')
    assert sha(root / 'fitted.json') == lock['fitted_sha256']
    assert lock['jobs'] == protocol['evaluation_jobs']
    assert fitted['feature_names'] == protocol['features']
    for name, digest in protocol['sources'].items():
        assert sha(root / name) == digest, f'Locked source changed: {name}'
    for name, digest in lock['collection_sha256'].items():
        assert sha(root / name) == digest, f'Fitted input changed: {name}'
    jobs = [j for j in protocol['evaluation_jobs'] if j[3] == 'teacher']
    assert len(jobs) == 20
    paths = [root / j[0] / f'{j[1]}_{j[2]}_{j[3]}.json' for j in jobs]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise RuntimeError(f'Wait for all evaluation teacher runs: {len(missing)} files missing')
    inputs, per_run = {}, []
    for job, path in zip(jobs, paths):
        data = read(path)
        assert [data[k] for k in ('stage', 'task', 'seed', 'mode')] == job
        assert data['failure'] is None and data['steps'] == protocol['steps']
        assert len(data['events']) == 90
        assert data['seed'] not in protocol['fit_seeds']
        assert data['seed'] in protocol['evaluation_seeds']
        inputs[str(path.relative_to(root))] = sha(path)
        fit = fitted['models'][data['task']]
        errors = {mode: [] for mode in MODES}
        event_errors = []
        for event in data['events']:
            phase = event['phase']
            x = np.asarray(event['features'], dtype=np.float64)
            q0 = np.asarray(event['original_q'], dtype=np.float64)
            target = q0 + np.asarray(event['target_delta'], dtype=np.float64)
            assert np.isfinite(x).all() and np.isfinite(target).all()
            assert q0.shape == target.shape == (10,)
            assert np.linalg.norm(target) <= 1. + 1e-10
            row = dict(step=event['step'], phase=phase, teacher_accepted=event['accepted'])
            for mode in MODES:
                estimated_q = project(q0 + predict(fit, mode, phase, x))
                error = float(np.sum((estimated_q - target) ** 2))
                errors[mode].append(error)
                row[mode] = error
            event_errors.append(row)
        means = {mode: float(np.mean(values)) for mode, values in errors.items()}
        per_run.append(dict(task=data['task'], seed=data['seed'], n_events=len(data['events']),
                            teacher_accepted=sum(e['accepted'] for e in data['events']),
                            mean_squared_l2_coefficient_error=means,
                            relative_error_reduction_vs_phase_percent={
                                mode: reduction(means[mode], means['phase']) for mode in ('state', 'shuffled')},
                            event_squared_l2_errors=event_errors))
    per_run.sort(key=lambda r: (r['task'], r['seed']))

    per_task = {}
    for task in fitted['models']:
        rows = [r for r in per_run if r['task'] == task]
        assert [r['seed'] for r in rows] == sorted(protocol['evaluation_seeds'])
        assert len(rows) == 10
        error_summary = {mode: stats([r['mean_squared_l2_coefficient_error'][mode] for r in rows]) for mode in MODES}
        pairs = {}
        for mode in ('state', 'shuffled'):
            paired = [dict(seed=r['seed'],
                           phase_error=r['mean_squared_l2_coefficient_error']['phase'],
                           candidate_error=r['mean_squared_l2_coefficient_error'][mode],
                           candidate_minus_phase_error=r['mean_squared_l2_coefficient_error'][mode] - r['mean_squared_l2_coefficient_error']['phase'],
                           relative_error_reduction_percent=r['relative_error_reduction_vs_phase_percent'][mode])
                      for r in rows]
            relative = [r['relative_error_reduction_percent'] for r in paired if r['relative_error_reduction_percent'] is not None]
            pairs[mode + '_vs_phase'] = dict(
                paired_seed_values=paired,
                error_difference_summary=stats([r['candidate_minus_phase_error'] for r in paired]),
                per_seed_relative_error_reduction_percent=stats(relative) if relative else None,
                relative_reduction_of_mean_error_percent=reduction(error_summary[mode]['mean'], error_summary['phase']['mean']),
                seeds_with_lower_error=sum(r['candidate_error'] < r['phase_error'] for r in paired),
                seeds_with_equal_error=sum(r['candidate_error'] == r['phase_error'] for r in paired),
                seeds_with_higher_error=sum(r['candidate_error'] > r['phase_error'] for r in paired))
        per_task[task] = dict(n_seed_runs=len(rows), n_events_per_run=90,
                              per_run_error_summary=error_summary, paired_comparisons=pairs)

    return dict(
        diagnostic_source_sha256=sha(Path(__file__)),
        protocol_sha256=sha(root / 'protocol.json'), fitted_sha256=sha(root / 'fitted.json'),
        evaluation_lock_sha256=sha(root / 'evaluation_lock.json'), inputs=inputs,
        metadata=dict(
            kind='posthoc descriptive held-out prediction diagnostic',
            independent_unit='a complete evaluation teacher trajectory indexed by seed; 10 fresh seeds per task',
            event_unit='a teacher event nested in a trajectory; 90 dependent events per run',
            total_runs=20, total_events=1800,
            target='stored original_q plus accepted target_delta; rejected teacher events retain original_q',
            prediction='frozen phase/state/shuffled prediction added to original_q and projected to the unit L2 ball',
            error='sum of squared differences over ten normalized coefficients, averaged over 90 events within each run',
            error_units='dimensionless',
            aggregation='equal weight for each run; mean, median, minimum and maximum across ten seed runs',
            relative_reduction='100 percent times phase error minus candidate error divided by phase error; undefined if phase error is zero',
            numerical_backend='NumPy FP64; no Torch/model execution',
            limitations=[
                'No fitting, hyperparameter selection, training, early stopping, or candidate change occurs in this diagnostic.',
                'The fit and its alpha selections were frozen before these evaluation teacher trajectories.',
                'Errors are evaluated on the same teacher states for all three predictors, so each comparison is paired within seed.',
                'These teacher trajectories differ from the state/shuffled deployment trajectories; this does not measure all on-policy distribution shift.',
                'Lower coefficient error does not prove lower task loss, better final accuracy, or better computational efficiency.',
                'Within-run events are dependent; no significance tests or event-level confidence intervals are reported.',
                'The ratio of average errors and the average of per-seed relative reductions are distinct and both are named explicitly.',
                'This is a posthoc descriptive use of fresh evaluation seeds, not an independently preregistered confirmation study.',
            ]),
        per_run=per_run, per_task=per_task)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / 'heldout_prediction.json'
    assert not output.exists(), f'Refusing to overwrite {output}'
    result = analyse(root)
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(output=str(output), source_sha256=sha(Path(__file__)),
                          result_sha256=sha(output), result_bytes=output.stat().st_size,
                          per_task={task: dict(errors=row['per_run_error_summary'],
                              comparisons={name: {k:v for k,v in value.items() if k != 'paired_seed_values'}
                                           for name,value in row['paired_comparisons'].items()})
                                    for task,row in result['per_task'].items()})))


if __name__ == '__main__':
    main()
