"""Locked Memory-led selection and confirmation for information preservation.

No optimizer steps. Confirmation checkpoints are hashed and locked before
generating Test data; every per-run Test prediction is retained. Uncertainty
uses paired seeds, conditional on the single shared Test set per endpoint.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

import pilot
import info as tr

TEST_N = 2048
FAMILY_SIZE = 9
FAMILY_ALPHA = .05
ID_MARGIN_PP = 2.
PRIMARY_MEAN_THRESHOLD_PP = 2.
MEMORY_MEAN_THRESHOLD_PP = 10.


def now():
    return datetime.now(timezone.utc).isoformat()


def write_tsv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if not rows:
        raise ValueError('Refuse empty tabular output')
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def write_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def percent(score):
    if score is None:
        return None
    return 100. * score[0] / score[1]


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    return dict(n=int(len(values)), mean=float(values.mean()),
                median=float(np.median(values)), minimum=float(values.min()),
                maximum=float(values.max()))


def compact_row(path, row):
    result = {key: value for key, value in row.items()
              if key not in ('batch_digests', 'auxiliary_permutation_digests', 'curve', 'initial_diagnostic', 'final_diagnostic')}
    result['row_path'] = str(path)
    result['row_sha256'] = tr.sha(path)
    return result


def load_and_audit(phase, methods):
    protocol = tr.check_lock()
    protocol_hash = tr.sha('protocol.json')
    expected = list(itertools.product(tr.TASKS, tr.SEEDS[phase], methods))
    expected_names = {f'{task}_{seed}_{method}.json' for task, seed, method in expected}
    actual_names = {p.name for p in (Path('runs') / phase).glob('*.json')}
    errors, rows, paths = [], [], {}
    if expected_names != actual_names:
        errors.append(dict(reason='Unexpected or missing run files',
                           missing=sorted(expected_names - actual_names),
                           extra=sorted(actual_names - expected_names)))
    for task, seed, method in expected:
        path = Path('runs') / phase / f'{task}_{seed}_{method}.json'
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        paths[(task, seed, method)] = path
        rows.append(row)
        if (row['phase'], row['task'], row['seed'], row['method']) != (phase, task, seed, method):
            errors.append(dict(reason='Run identity mismatch', path=str(path)))
        if row['steps'] != tr.STEPS or row['failure'] or row['optimizer_step_calls'] != tr.STEPS:
            errors.append(dict(reason='Incomplete/failed run', path=str(path),
                               steps=row['steps'], optimizer_step_calls=row['optimizer_step_calls'],
                               failure=row['failure']))
        if row['source_hashes'] != tr.sources() or row['protocol_sha256'] != protocol_hash:
            errors.append(dict(reason='Source/protocol mismatch', path=str(path)))
        weights = Path(row['weight_path'])
        if not weights.exists() or tr.sha(weights) != row['weight_sha256']:
            errors.append(dict(reason='Checkpoint missing or hash mismatch', path=str(weights)))
        digests = row['batch_digests']
        stream = hashlib.sha256(b''.join(bytes.fromhex(d) for d in digests)).hexdigest()
        if len(digests) != tr.STEPS or stream != row['stream']:
            errors.append(dict(reason='Training stream mismatch', path=str(path)))
        auxiliary = row['auxiliary_permutation_digests']
        auxiliary_stream = hashlib.sha256(b''.join(bytes.fromhex(d) for d in auxiliary)).hexdigest()
        if len(auxiliary) != tr.STEPS or auxiliary_stream != row['auxiliary_permutation_stream']:
            errors.append(dict(reason='Auxiliary permutation stream mismatch', path=str(path)))
        if row['params'] != 56288 or row['inference_params'] != 51424:
            errors.append(dict(reason='Training/inference parameter count mismatch', path=str(path)))
        expected_active = 56288 if tr.LAMBDAS[method] > 0 else 51424
        if row['parameters_receiving_training_gradients'] != expected_active or row['lambda_aux'] != tr.LAMBDAS[method]:
            errors.append(dict(reason='Auxiliary strength/active parameter count mismatch', path=str(path)))
    paired = []
    for task, seed in itertools.product(tr.TASKS, tr.SEEDS[phase]):
        group = [r for r in rows if r['task'] == task and r['seed'] == seed]
        ok = len(group) == len(methods)
        ok = ok and len({(r['initial'], r['stream'], r['params']) for r in group}) == 1
        ok = ok and len({(r['initial_main'], r['auxiliary_permutation_stream'], r['inference_params']) for r in group}) == 1
        ok = ok and len({json.dumps(r['validation_hashes'], sort_keys=True) for r in group}) == 1
        paired.append(dict(task=task, seed=seed, matched=ok))
        if not ok:
            errors.append(dict(reason='Paired initialization/data/parameters mismatch', task=task, seed=seed))
    audit = dict(phase=phase, planned=len(expected), observed=len(rows),
                 all_complete=len(rows) == len(expected) and all(r['steps'] == tr.STEPS and not r['failure'] for r in rows),
                 optimizer_step_calls=sum(r['optimizer_step_calls'] for r in rows),
                 pairing=paired, errors=errors, passed=not errors,
                 source_hashes=tr.sources(), protocol_sha256=protocol_hash,
                 analysis_sha256=tr.sha(__file__), timestamp_utc=now())
    return rows, paths, audit, protocol


def raw_summaries(phase, rows, paths):
    directory = Path('summary') / phase
    directory.mkdir(parents=True, exist_ok=True)
    compact = [compact_row(paths[(r['task'], r['seed'], r['method'])], r) for r in rows]
    tr.write_json(directory / 'raw_runs.json', compact)
    summary = []
    for task, method in itertools.product(tr.TASKS, dict.fromkeys(r['method'] for r in rows)):
        group = [r for r in rows if r['task'] == task and r['method'] == method and not r['failure']]
        if not group:
            continue
        id_score = distribution([percent(r['val']) for r in group])
        ood_score = distribution([percent(r['ood_val']) for r in group]) if task == 'addition' else None
        seconds = distribution([r['training_seconds'] for r in group])
        final_cos_values = [r.get('final_diagnostic', {}).get('param_cosine') for r in group if r.get('final_diagnostic')]
        final_cos_values = [value for value in final_cos_values if value is not None]
        final_cos = distribution(final_cos_values) if final_cos_values else None
        summary.append(dict(task=task, method=method, n=len(group),
                            id_mean_percent=id_score['mean'], id_median_percent=id_score['median'],
                            id_min_percent=id_score['minimum'], id_max_percent=id_score['maximum'],
                            ood_mean_percent=ood_score['mean'] if ood_score else None,
                            ood_median_percent=ood_score['median'] if ood_score else None,
                            ood_min_percent=ood_score['minimum'] if ood_score else None,
                            ood_max_percent=ood_score['maximum'] if ood_score else None,
                            train_seconds_median=seconds['median'], train_seconds_min=seconds['minimum'],
                            train_seconds_max=seconds['maximum'],
                            clip_fraction_mean=float(np.mean([r['clips']/tr.STEPS for r in group])),
                            final_parameter_gradient_cosine_mean=final_cos['mean'] if final_cos else None))
    tr.write_json(directory / 'grid_summary.json', summary)
    write_tsv(directory / 'grid_summary.tsv', summary)
    return summary


def matched_shuffle(candidate):
    if candidate not in tr.CANDIDATES or not candidate.startswith('aux'):
        raise ValueError('Expected a registered reconstruction candidate')
    method = 'shuffle'+candidate[3:]
    if method not in tr.METHODS:
        raise ValueError('Missing matched shuffle arm')
    return method


def discovery():
    rows, paths, audit, _ = load_and_audit('discovery', tr.METHODS)
    tr.write_json('summary/discovery/audit.json', audit)
    if not audit['passed']:
        raise RuntimeError('Discovery audit failed; no candidate selected')
    grid = raw_summaries('discovery', rows, paths)
    addition = {r['method']: r for r in grid if r['task'] == 'addition'}
    memory = {r['method']: r for r in grid if r['task'] == 'memory'}
    baseline = memory['native']['id_mean_percent']
    eligible = [method for method in tr.CANDIDATES
                if memory[method]['id_mean_percent'] > baseline + MEMORY_MEAN_THRESHOLD_PP]
    ranked = sorted(eligible, key=lambda method: (-memory[method]['id_mean_percent'],
                                                 -addition[method]['ood_mean_percent'],
                                                 -addition[method]['id_mean_percent'],
                                                 tr.CANDIDATES.index(method)))
    selected = ranked[0] if ranked else 'native'
    evidence = {str(path): tr.sha(path) for path in paths.values()}
    selection = dict(selected_method=selected, eligible=bool(ranked),
                     selected_shuffle=matched_shuffle(selected) if ranked else None,
                     matched_shuffle_method=matched_shuffle(selected) if ranked else None,
                     no_innovation_selected=not bool(ranked),
                     candidate_order=list(tr.CANDIDATES), eligible_candidates=eligible,
                     rank=ranked, native_memory_mean_percent=baseline,
                     memory_eligibility_threshold_percent=baseline+MEMORY_MEAN_THRESHOLD_PP,
                     eligibility_threshold_is_strict=True,
                     selection_rule='Among three fixed reconstruction candidates with mean Memory ID > native Memory ID + 10 pp, maximize Memory ID; tie: higher Mod4 OOD, higher Mod4 ID, then lower lambda.',
                     memory_used_to_select=True, test_generated_or_used=False,
                     selected_same_method_for_both_confirmation_tasks=True,
                     evidence={method: {'memory': memory[method], 'addition': addition[method]}
                               for method in ('native',)+tr.CANDIDATES},
                     evidence_hashes=evidence, source_hashes=tr.sources(),
                     analysis_sha256=tr.sha(__file__), protocol_sha256=tr.sha('protocol.json'),
                     timestamp_utc=now())
    tr.write_json('selection.json', selection)
    print(json.dumps(selection, indent=2), flush=True)


def paired_statistics(candidate_scores, control_scores, seeds):
    if len(candidate_scores) != len(control_scores) or len(seeds) != len(candidate_scores):
        raise ValueError('Unpaired samples')
    candidate = np.asarray(candidate_scores, dtype=np.float64)
    control = np.asarray(control_scores, dtype=np.float64)
    delta = candidate-control
    n = len(delta)
    if n < 2:
        raise ValueError('At least two independent paired seeds are required')
    mean, sd = float(delta.mean()), float(delta.std(ddof=1))
    se = sd/math.sqrt(n)
    critical = float(stats.t.ppf(1.-FAMILY_ALPHA/(2*FAMILY_SIZE), df=n-1))
    low, high = mean-critical*se, mean+critical*se
    statistic = mean/se if se > 0. else None
    p = float(2*stats.t.sf(abs(statistic), df=n-1)) if statistic is not None else (1. if mean == 0. else 0.)
    return dict(n=n, seeds=list(seeds), candidate_percent=candidate.tolist(), control_percent=control.tolist(),
                delta_pp=delta.tolist(), candidate=distribution(candidate), control=distribution(control),
                mean_delta_pp=mean, median_delta_pp=float(np.median(delta)),
                minimum_delta_pp=float(delta.min()), maximum_delta_pp=float(delta.max()),
                sd_delta_pp=sd, standard_error_pp=se, ci_lower_pp=float(low), ci_upper_pp=float(high),
                individual_confidence=1.-FAMILY_ALPHA/FAMILY_SIZE, family_size=FAMILY_SIZE,
                nominal_family_confidence=1.-FAMILY_ALPHA, degrees_of_freedom=n-1,
                t_critical=critical, t_statistic=statistic, p_two_sided=p,
                p_two_sided_bonferroni=min(1., FAMILY_SIZE*p),
                wins=int((delta>0).sum()), ties=int((delta==0).sum()), losses=int((delta<0).sum()),
                uncertainty_unit='paired seed; conditional on shared fixed Test data',
                inference_assumption='independent seed pairs; paired t approximation for their mean differences')


def verdict(endpoints, comparator='native'):
    memory, addition_id, addition_ood = (endpoints[name] for name in ('memory_id', 'addition_id', 'addition_ood'))
    if comparator == 'residual':
        checks = dict(ood_mean_above_2pp=addition_ood['mean_delta_pp'] > PRIMARY_MEAN_THRESHOLD_PP,
                      ood_lower_above_zero=addition_ood['ci_lower_pp'] > 0.,
                      addition_id_lower_above_minus2=addition_id['ci_lower_pp'] > -ID_MARGIN_PP,
                      memory_id_lower_above_minus2=memory['ci_lower_pp'] > -ID_MARGIN_PP)
        fails = dict(ood_upper_at_most_zero=addition_ood['ci_upper_pp'] <= 0.,
                     addition_id_upper_below_minus2=addition_id['ci_upper_pp'] < -ID_MARGIN_PP,
                     memory_id_upper_below_minus2=memory['ci_upper_pp'] < -ID_MARGIN_PP)
    else:
        checks = dict(memory_mean_above_10pp=memory['mean_delta_pp'] > MEMORY_MEAN_THRESHOLD_PP,
                      memory_lower_above_zero=memory['ci_lower_pp'] > 0.,
                      addition_id_lower_above_minus2=addition_id['ci_lower_pp'] > -ID_MARGIN_PP,
                      addition_ood_lower_above_minus2=addition_ood['ci_lower_pp'] > -ID_MARGIN_PP)
        fails = dict(memory_upper_at_most_zero=memory['ci_upper_pp'] <= 0.,
                     addition_id_upper_below_minus2=addition_id['ci_upper_pp'] < -ID_MARGIN_PP,
                     addition_ood_upper_below_minus2=addition_ood['ci_upper_pp'] < -ID_MARGIN_PP)
    status = 'PASS' if all(checks.values()) else ('FAIL' if any(fails.values()) else 'UNCERTAIN')
    return dict(status=status, pass_checks=checks, fail_checks=fails)


def test_sets():
    split = tr.SPLITS['confirmation']
    return {'memory': {'test': pilot.sample(np.random.default_rng(split['test']), TEST_N, 'memory')},
            'addition': {'test': pilot.sample(np.random.default_rng(split['test']), TEST_N, 'addition'),
                         'ood_test': pilot.sample(np.random.default_rng(split['ood_test']), TEST_N, 'addition', True)}}


def confirmation():
    selection = json.loads(Path('selection.json').read_text())
    if not selection['eligible']:
        raise RuntimeError('No eligible innovation; confirmation is not scheduled')
    if selection['analysis_sha256'] != tr.sha(__file__):
        raise RuntimeError('Analyzer changed after candidate selection')
    if selection['source_hashes'] != tr.sources() or selection['protocol_sha256'] != tr.sha('protocol.json'):
        raise RuntimeError('Selection source/protocol mismatch')
    selected = selection['selected_method']
    shuffle = matched_shuffle(selected)
    if selection['matched_shuffle_method'] != shuffle or selection['selected_shuffle'] != shuffle:
        raise RuntimeError('Matched shuffle changed after selection')
    methods = ('native', 'residual', selected, shuffle)
    rows, paths, audit, _ = load_and_audit('confirmation', methods)
    tr.write_json('summary/confirmation/audit.json', audit)
    if not audit['passed']:
        raise RuntimeError('Confirmation audit failed; Test remains untouched')
    jobs = json.loads(Path('confirmation_jobs.json').read_text())
    if jobs['selection_sha256'] != tr.sha('selection.json'):
        raise RuntimeError('Selection changed after confirmation training started')
    raw_summaries('confirmation', rows, paths)
    directory = Path('summary/confirmation')
    lock = dict(timestamp_utc=now(), selected_method=selected,
                selection_sha256=tr.sha('selection.json'), protocol_sha256=tr.sha('protocol.json'),
                source_hashes=tr.sources(), analysis_sha256=tr.sha(__file__),
                test_generated=False, test_evaluated=False, test_n=TEST_N,
                test_seeds={key: tr.SPLITS['confirmation'][key] for key in ('test', 'ood_test')},
                weights=[dict(path=r['weight_path'], sha256=r['weight_sha256'], param_digest=r['param_digest'],
                              run_path=str(paths[(r['task'], r['seed'], r['method'])]),
                              run_sha256=tr.sha(paths[(r['task'], r['seed'], r['method'])])) for r in rows])
    tr.write_json(directory / 'weights_lock.json', lock)
    # No Test sample construction occurs anywhere above this write.
    pilot.worker()
    data = test_sets()
    data_arrays = {f'{task}__{name}__{i}': tensor.numpy() for task, sets in data.items()
                   for name, batch in sets.items() for i, tensor in enumerate(batch)}
    write_npz(directory / 'test_inputs.npz', data_arrays)
    hashes = {task: {name: pilot.digest(batch) for name, batch in sets.items()} for task, sets in data.items()}
    scores, aggregate = [], {}
    for index, row in enumerate(rows, 1):
        task, seed, method = row['task'], row['seed'], row['method']
        identity = f'{task}_{seed}_{method}'
        try:
            if tr.sha(row['weight_path']) != row['weight_sha256']:
                raise RuntimeError('Checkpoint changed after lock')
            model = tr.Model(method)
            model.load_state_dict(torch.load(row['weight_path'], map_location='cpu', weights_only=True))
            model.eval()
            if pilot.digest(model.parameters()) != row['param_digest']:
                raise RuntimeError('Loaded parameter digest mismatch')
            record = dict(task=task, seed=seed, method=method, weights_sha256=row['weight_sha256'], scores={})
            predictions = {}
            with torch.no_grad():
                for name, batch in data[task].items():
                    z = torch.cat([model(tuple(t[i:i+64] for t in batch)) for i in range(0, TEST_N, 64)])
                    pred = z.argmax(-1).numpy().astype(np.int16)
                    truth = batch[-1].numpy().astype(np.int16)
                    correct = int((pred == truth).sum())
                    ce = float(F.cross_entropy(z, batch[-1]))
                    record['scores'][name] = [correct, TEST_N, ce]
                    predictions[name] = pred
                    predictions[name+'_target'] = truth
                    aggregate[f'{identity}__{name}'] = pred
                    aggregate[f'{task}__{name}__target'] = truth
            pred_path = directory / 'predictions' / (identity+'.npz')
            write_npz(pred_path, predictions)
            record.update(predictions_path=str(pred_path), predictions_sha256=tr.sha(pred_path))
            tr.write_json(directory / 'scores' / (identity+'.json'), record)
            scores.append(record)
            print(json.dumps(dict(index=index, total=len(rows), **record)), flush=True)
        except Exception:
            tr.write_json(directory / 'evaluation_failure.json',
                          dict(identity=identity, completed=len(scores), timestamp_utc=now(), traceback=traceback.format_exc()))
            raise
    write_npz(directory / 'test_predictions.npz', aggregate)
    tr.write_json(directory / 'test_scores.json', scores)
    table = {(r['task'], r['seed'], r['method']): r for r in scores}
    endpoints = {'addition_ood': ('addition', 'ood_test'), 'addition_id': ('addition', 'test'),
                 'memory_id': ('memory', 'test')}
    comparisons, verdicts, long_rows = {}, {}, []
    for control in ('native', 'residual', shuffle):
        current = {}
        for endpoint, (task, metric) in endpoints.items():
            candidate_values = [percent(table[(task, seed, selected)]['scores'][metric]) for seed in tr.SEEDS['confirmation']]
            control_values = [percent(table[(task, seed, control)]['scores'][metric]) for seed in tr.SEEDS['confirmation']]
            result = paired_statistics(candidate_values, control_values, tr.SEEDS['confirmation'])
            current[endpoint] = result
            long_rows.append(dict(comparator=control, endpoint=endpoint, candidate=selected, n=result['n'],
                                  candidate_mean_percent=result['candidate']['mean'],
                                  control_mean_percent=result['control']['mean'], mean_delta_pp=result['mean_delta_pp'],
                                  median_delta_pp=result['median_delta_pp'], ci_lower_pp=result['ci_lower_pp'],
                                  ci_upper_pp=result['ci_upper_pp'], wins=result['wins'], ties=result['ties'], losses=result['losses'],
                                  p_two_sided_bonferroni=result['p_two_sided_bonferroni']))
        comparisons[control], verdicts[control] = current, verdict(current, control)
    summary = dict(selected_method=selected, matched_shuffle_method=shuffle, comparisons=comparisons, decisions=verdicts,
                   endpoints=list(endpoints), family_size=FAMILY_SIZE, family_alpha=FAMILY_ALPHA,
                   individual_ci_confidence=1.-FAMILY_ALPHA/FAMILY_SIZE, test_n_per_endpoint=TEST_N,
                   test_hashes=hashes, count_models=len(rows), count_endpoint_evaluations=sum(len(r['scores']) for r in scores),
                   optimizer_step_calls=sum(r['optimizer_step_calls'] for r in rows),
                   analysis_optimizer_step_calls=0,
                   limitations=['Only ten seed pairs; paired-t intervals assume independent approximately normal seed effects.',
                                'All seed pairs share each fixed Test set; intervals do not quantify Test-set resampling uncertainty.',
                                'Initialization and training-data seeds are coupled, so their separate causal contributions are not identified.',
                                'Same training updates, not equal wall time; train-only auxiliary heads and losses add training work.',
                                'One candidate selected on Memory validation and applied unchanged to both tasks; no selection on Test.'])
    tr.write_json(directory / 'summary.json', summary)
    write_tsv(directory / 'primary.tsv', long_rows)
    tr.write_json(directory / 'evaluation_lock.json',
                  dict(timestamp_utc=now(), complete=True, test_hashes=hashes,
                       weights_lock_sha256=tr.sha(directory / 'weights_lock.json'),
                       test_inputs_sha256=tr.sha(directory / 'test_inputs.npz'),
                       test_predictions_sha256=tr.sha(directory / 'test_predictions.npz'),
                       test_scores_sha256=tr.sha(directory / 'test_scores.json'),
                       summary_sha256=tr.sha(directory / 'summary.json'),
                       model_evaluations=len(rows), endpoint_evaluations=summary['count_endpoint_evaluations'],
                       analysis_sha256=tr.sha(__file__), source_hashes=tr.sources(), optimizer_steps=0))
    print(json.dumps(dict(selected_method=selected, decisions=verdicts, comparisons=long_rows), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('discovery', 'confirmation'))
    args = parser.parse_args()
    if args.phase == 'discovery':
        discovery()
    else:
        confirmation()


if __name__ == '__main__':
    main()
