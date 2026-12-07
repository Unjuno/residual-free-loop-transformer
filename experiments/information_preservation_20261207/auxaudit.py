"""Recount saved predictions and independently recompute reported decisions.

Read-only analysis of existing artifacts: no model construction, no inference,
no Test generation, no optimizer steps. Does not import the main analyzer.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check(condition, description, evidence=None):
    if not condition:
        raise AssertionError(dict(check=description, evidence=evidence))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-10)


def recount_phase(phase, methods, protocol):
    expected = [(task, seed, method) for task in ('memory', 'addition')
                for seed in protocol['seeds'][phase] for method in methods]
    paths = {p.name: p for p in (Path('runs')/phase).glob('*.json')}
    check(set(paths) == {f'{task}_{seed}_{method}.json' for task, seed, method in expected},
          phase+' exact run set')
    rows = {}
    for task, seed, method in expected:
        path = paths[f'{task}_{seed}_{method}.json']
        row = read(path)
        check((row['task'], row['seed'], row['method'], row['phase']) == (task, seed, method, phase), 'run identity')
        check(row['steps'] == 1800 and row['optimizer_step_calls'] == 1800 and row['failure'] is None, 'run completion')
        check(row['source_hashes'] == protocol['source_hashes'], 'run source hashes')
        check(row['protocol_sha256'] == sha('protocol.json'), 'run protocol hash')
        check(sha(row['weight_path']) == row['weight_sha256'], 'checkpoint bytes')
        check(len(row['batch_digests']) == 1800, 'batch count')
        stream = hashlib.sha256(bytes.fromhex(''.join(row['batch_digests']))).hexdigest()
        check(stream == row['stream'], 'batch stream digest')
        check(row['params'] == 56288 and row['inference_params'] == 51424, 'training/inference parameter count')
        check(row['parameters_receiving_training_gradients'] == (56288 if row['lambda_aux'] > 0 else 51424), 'active-gradient parameter count')
        aux_stream = hashlib.sha256(bytes.fromhex(''.join(row['auxiliary_permutation_digests']))).hexdigest()
        check(len(row['auxiliary_permutation_digests']) == 1800 and aux_stream == row['auxiliary_permutation_stream'], 'auxiliary permutation stream')
        rows[(task, seed, method)] = row
    for task in ('memory', 'addition'):
        for seed in protocol['seeds'][phase]:
            group = [rows[(task, seed, method)] for method in methods]
            check(len({(r['initial'], r['stream'], r['params']) for r in group}) == 1,
                  'paired initialization/data/parameter count')
            check(len({(r['initial_main'],r['auxiliary_permutation_stream'],r['inference_params']) for r in group}) == 1, 'paired main initialization/permutation stream/inference count')
            check(len({json.dumps(r['validation_hashes'], sort_keys=True) for r in group}) == 1,
                  'paired validation data')
    return rows


def select_again(rows, protocol):
    seeds = protocol['seeds']['discovery']
    def accuracy(task, method, metric):
        values = [rows[(task, seed, method)][metric] for seed in seeds]
        return sum(100*c/n for c,n,_ in values)/len(values)
    base = accuracy('memory', 'native', 'val')
    eligible = [method for method in protocol['candidates'] if accuracy('memory', method, 'val') > base+10]
    ranked = sorted(eligible, key=lambda method: (-accuracy('memory', method, 'val'),
                                                 -accuracy('addition', method, 'ood_val'),
                                                 -accuracy('addition', method, 'val'),
                                                 protocol['candidates'].index(method)))
    return (ranked[0] if ranked else 'native'), eligible, ranked


def independent_stats(candidate_counts, reference_counts, total=2048):
    candidate = np.array(candidate_counts, dtype=float)*100/total
    reference = np.array(reference_counts, dtype=float)*100/total
    delta = (np.array(candidate_counts)-np.array(reference_counts))*100/total
    n = len(delta)
    mean = sum(delta)/n
    # Explicit centered sum of squares, independent of analyzer's std call.
    standard_error = math.sqrt(sum((float(d)-mean)**2 for d in delta)/(n*(n-1)))
    critical = stats.t.isf(.05/18, n-1)
    lower, upper = mean-critical*standard_error, mean+critical*standard_error
    if standard_error == 0:
        pvalue = 1. if mean == 0 else 0.
    else:
        pvalue = float(stats.ttest_rel(candidate, reference).pvalue)
    return dict(mean_delta_pp=float(mean), median_delta_pp=float(np.median(delta)),
                standard_error_pp=standard_error, ci_lower_pp=float(lower), ci_upper_pp=float(upper),
                wins=int((delta>0).sum()), ties=int((delta==0).sum()), losses=int((delta<0).sum()),
                p_two_sided_bonferroni=min(1., 9*pvalue), delta_pp=delta.tolist())


def decide_again(values, comparator):
    memory, addition, ood = values['memory_id'], values['addition_id'], values['addition_ood']
    if comparator == 'residual':
        if (ood['mean_delta_pp'] > 2 and ood['ci_lower_pp'] > 0
            and addition['ci_lower_pp'] > -2 and memory['ci_lower_pp'] > -2):
            return 'PASS'
        if ood['ci_upper_pp'] <= 0 or addition['ci_upper_pp'] < -2 or memory['ci_upper_pp'] < -2:
            return 'FAIL'
    else:
        if (memory['mean_delta_pp'] > 10 and memory['ci_lower_pp'] > 0
            and addition['ci_lower_pp'] > -2 and ood['ci_lower_pp'] > -2):
            return 'PASS'
        if memory['ci_upper_pp'] <= 0 or addition['ci_upper_pp'] < -2 or ood['ci_upper_pp'] < -2:
            return 'FAIL'
    return 'UNCERTAIN'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='independent_audit.json')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    protocol = read('protocol.json')
    check(all(sha(path) == digest for path, digest in protocol['source_hashes'].items()), 'current source lock')
    check(set(protocol['seeds']['discovery']).isdisjoint(protocol['seeds']['confirmation']), 'disjoint seed stages')
    discovery = recount_phase('discovery', protocol['methods'], protocol)
    method, eligible, ranked = select_again(discovery, protocol)
    selected = read('selection.json')
    check(selected['selected_method'] == method and selected['eligible'] == bool(eligible), 'selected method')
    check(selected['rank'] == ranked and selected['eligible_candidates'] == eligible, 'candidate eligibility and ordering')
    check(selected['analysis_sha256'] == sha('auxanalyze.py'), 'analyzer remained fixed')
    check(all(sha(path) == digest for path, digest in selected['evidence_hashes'].items()), 'selection evidence unchanged')
    if not eligible:
        result = dict(status='PASS', innovation_selected=False, discovery_runs=len(discovery),
                      checkpoints_hash_verified=len(discovery), confirmation_runs=0, test_evaluations=0,
                      audit_source_sha256=sha(__file__),
                      preflight_optimizer_steps=read('preflight.json')['counts']['optimizer_step_calls'],
                      optimizer_step_calls=sum(row['optimizer_step_calls'] for row in discovery.values()),
                      audit_model_forward_passes=0, audit_optimizer_steps=0)
        output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result))
        return
    shuffle = 'shuffle'+method[3:]
    check(selected['selected_shuffle'] == selected['matched_shuffle_method'] == shuffle, 'matched shuffle')
    confirmation = recount_phase('confirmation', ('native', 'residual', method, shuffle), protocol)
    directory = Path('summary/confirmation')
    weights_lock = read(directory/'weights_lock.json')
    check(weights_lock['test_generated'] is False and weights_lock['test_evaluated'] is False, 'pre-Test weights lock declaration')
    check(weights_lock['selection_sha256'] == sha('selection.json'), 'weights selection lock')
    for entry in weights_lock['weights']:
        check(sha(entry['path']) == entry['sha256'], 'weights lock bytes')
        check(sha(entry['run_path']) == entry['run_sha256'], 'weights lock run rows')
    check(len(weights_lock['weights']) == len(confirmation), 'all confirmation weights locked')
    check({entry['path'] for entry in weights_lock['weights']} == {row['weight_path'] for row in confirmation.values()}, 'exact checkpoint set locked')
    evaluation = read(directory/'evaluation_lock.json')
    check(evaluation['complete'], 'evaluation completion')
    for field, filename in [('weights_lock_sha256','weights_lock.json'), ('test_inputs_sha256','test_inputs.npz'),
                            ('test_predictions_sha256','test_predictions.npz'),('test_scores_sha256','test_scores.json'),
                            ('summary_sha256','summary.json')]:
        check(evaluation[field] == sha(directory/filename), 'evaluation artifact hash '+filename)
    raw_scores = read(directory/'test_scores.json')
    scores = {(r['task'],r['seed'],r['method']):r for r in raw_scores}
    check(set(scores) == set(confirmation), 'exact scored model set')
    counts, labels, data_hashes, checked_endpoints = {}, {}, {}, 0
    with np.load(directory/'test_inputs.npz', allow_pickle=False) as inputs:
        for task, metric in [('memory','test'),('addition','test'),('addition','ood_test')]:
            src,dst,start,bits,target = [inputs[f'{task}__{metric}__{i}'] for i in range(5)]
            check(target.shape == (2048,), 'target count')
            check(np.all(np.sort(src, axis=1) == np.arange(16)), 'source address permutation')
            if task == 'memory':
                expected_target = dst[np.arange(2048), np.argmax(src == start[:,None], axis=1)]
            else:
                expected_target = dst.sum(axis=1)%4
                hops = (bits*np.array([1,2,4])).sum(axis=1)
                check(np.all((hops>=5)&(hops<=7)) if metric=='ood_test' else np.all((hops>=1)&(hops<=4)),
                      'ID/OOD hop count range')
            check(np.array_equal(expected_target,target), 'cached labels match task definition')
            labels[(task,metric)] = target
            data_hashes.setdefault(task,{})[metric] = hashlib.sha256(b''.join(np.ascontiguousarray(a).tobytes()
                                                      for a in (src,dst,start,bits,target))).hexdigest()
    with np.load(directory/'test_predictions.npz', allow_pickle=False) as aggregate:
        for identity, row in scores.items():
            task,seed,arm = identity
            check(sha(row['predictions_path']) == row['predictions_sha256'], 'per-model predictions hash')
            check(row['weights_sha256'] == confirmation[identity]['weight_sha256'], 'evaluated weight identity')
            with np.load(row['predictions_path'], allow_pickle=False) as per_model:
                counts[identity] = {}
                for metric, score in row['scores'].items():
                    prediction, truth = per_model[metric], per_model[metric+'_target']
                    check(prediction.shape == truth.shape == (2048,), 'prediction count')
                    check(np.all((prediction>=0)&(prediction<16)), 'prediction class range')
                    check(np.array_equal(truth, labels[(task,metric)]), 'per-model target array')
                    correct = int(np.count_nonzero(prediction == truth))
                    check(score[0] == correct and score[1] == 2048, 'recounted accuracy')
                    check(np.array_equal(prediction, aggregate[f'{task}_{seed}_{arm}__{metric}']), 'aggregate prediction array')
                    check(np.array_equal(truth, aggregate[f'{task}__{metric}__target']), 'aggregate target array')
                    counts[identity][metric] = correct
                    checked_endpoints += 1
    check(data_hashes == evaluation['test_hashes'], 'cached Test hash')
    summary = read(directory/'summary.json')
    check(data_hashes == summary['test_hashes'], 'summary Test hash')
    seeds = protocol['seeds']['confirmation']
    recalculated, decisions = {}, {}
    for comparator in ('native','residual',shuffle):
        recalculated[comparator] = {}
        for endpoint, (task, metric) in {'addition_ood':('addition','ood_test'),
                                      'addition_id':('addition','test'), 'memory_id':('memory','test')}.items():
            c = [counts[(task,seed,method)][metric] for seed in seeds]
            r = [counts[(task,seed,comparator)][metric] for seed in seeds]
            independent = independent_stats(c,r)
            reported = summary['comparisons'][comparator][endpoint]
            for field in ('mean_delta_pp','median_delta_pp','standard_error_pp','ci_lower_pp','ci_upper_pp',
                          'wins','ties','losses','p_two_sided_bonferroni'):
                check(close(independent[field],reported[field]), 'independent statistic '+comparator+'/'+endpoint+'/'+field,
                      {'independent':independent[field],'reported':reported[field]})
            check(independent['delta_pp'] == reported['delta_pp'], 'all paired deltas')
            check(reported['seeds'] == seeds and reported['n'] == 10, 'all prespecified seeds retained')
            check(close(reported['individual_confidence'],1-.05/9) and reported['family_size']==9, 'nine-way interval family')
            recalculated[comparator][endpoint] = independent
        decisions[comparator] = decide_again(recalculated[comparator], comparator)
        check(decisions[comparator] == summary['decisions'][comparator]['status'], 'independent decision')
    result = dict(status='PASS', selected_method=method, candidate_rank=ranked,
                  discovery_runs=len(discovery), confirmation_runs=len(confirmation),
                  checkpoints_hash_verified=len(discovery)+len(confirmation),
                  predictions_recounted_endpoints=checked_endpoints,
                  optimizer_step_calls=sum(row['optimizer_step_calls'] for row in list(discovery.values())+list(confirmation.values())),
                  audit_model_forward_passes=0, audit_optimizer_steps=0,
                  preflight_optimizer_steps=read('preflight.json')['counts']['optimizer_step_calls'],
                  independently_recomputed=recalculated, decisions=decisions,
                  test_hashes=data_hashes, audit_source_sha256=sha(__file__),
                  limitations=['Recounts accuracy from saved predictions; cross entropy is not independently recomputed without logits.',
                               'Cached data labels are validated, but inference is deliberately not repeated.',
                               'No exhaustive semantic-duplicate audit between training and Test examples.',
                               'Nominal paired-t coverage is model based with only ten seed pairs, conditional on fixed Test examples.'])
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
