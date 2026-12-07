"""Independent recount from exported integers; does not import experiment code."""
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text())


def sha(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def check():
    directory = ROOT/'summary/confirmation'
    with (directory/'primary.tsv').open() as handle:
        primary = list(csv.DictReader(handle, delimiter='\t'))
    assert len(primary) == 2
    by_policy = {row['policy_id']: row for row in primary}
    baseline = 'm100_v100_c0'
    candidate = 'm000_v000_c1'
    assert set(by_policy) == {baseline, candidate}
    seeds = list(range(2026121100, 2026121110))
    for row in primary:
        assert list(map(int, row['seeds'].split(','))) == seeds
    saved_summary = read('summary/confirmation/summary.json')
    selection = read('selection.json')
    protocol = read('protocol.json')
    confirmation_lock = read('confirmation_lock.json')
    evaluation_lock = read('summary/confirmation/evaluation_lock.json')
    assert selection['selected_policy_id'] == candidate == saved_summary['selected_policy_id']
    assert selection['family_size'] == saved_summary['family_size'] == evaluation_lock['family_size'] == 2
    assert selection['analysis_source_sha256'] == evaluation_lock['analysis_source_sha256'] == sha('analyze_retention.py')
    assert selection['protocol_sha256'] == confirmation_lock['protocol_sha256'] == evaluation_lock['protocol_sha256'] == sha('protocol.json')
    assert confirmation_lock['selection_sha256'] == evaluation_lock['selection_sha256'] == sha('selection.json')
    assert evaluation_lock['confirmation_lock_sha256'] == sha('confirmation_lock.json')
    assert not evaluation_lock['test_generated_before_lock']
    assert not selection['tests_generated']
    assert datetime.fromisoformat(selection['locked_at']) < datetime.fromisoformat(evaluation_lock['created_at'])
    assert evaluation_lock['test_seed'] == 2026121114 and evaluation_lock['ood_test_seed'] == 2026121115
    assert evaluation_lock['test_n'] == 2048
    for name, digest in protocol['source_hashes'].items():
        assert sha(name) == digest
    for name, digest in selection['discovery_row_hashes'].items():
        assert sha(name) == digest
    assert len(selection['discovery_row_hashes']) == 600
    for name, digest in evaluation_lock['confirmation_row_hashes'].items():
        assert sha(name) == digest
    assert len(evaluation_lock['confirmation_row_hashes']) == 20
    for name, digest in evaluation_lock['weights'].items():
        assert sha(name) == digest
    assert confirmation_lock['jobs'] == [['confirmation', 'addition', 0, seed, [baseline, candidate]] for seed in seeds]
    n, denominator, family = 10, 2048, 2
    critical = float(t.ppf(1-.05/family/2, n-1))
    result, recounted = {}, 0
    with np.load(directory/'test_predictions.npz', allow_pickle=False) as predictions:
        for endpoint, column, summary_name in [('ID', 'id_test_correct_2048', 'test'),
                                                ('OOD', 'ood_test_correct_2048', 'ood_test')]:
            base_counts = list(map(int, by_policy[baseline][column].split(',')))
            selected_counts = list(map(int, by_policy[candidate][column].split(',')))
            assert len(base_counts) == len(selected_counts) == n
            assert all(0 <= value <= denominator for value in base_counts+selected_counts)
            for policy_id, counts in [(baseline, base_counts), (candidate, selected_counts)]:
                for seed, count in zip(seeds, counts):
                    target = predictions[summary_name+'_target']
                    predicted = predictions[f'{seed}_{policy_id}_{summary_name}']
                    assert len(target) == len(predicted) == denominator
                    assert int(np.count_nonzero(target == predicted)) == count
                    recounted += 1
            count_differences = [a-b for a, b in zip(selected_counts, base_counts)]
            difference_pp = [100*value/denominator for value in count_differences]
            mean = statistics.mean(difference_pp)
            se = statistics.stdev(difference_pp)/math.sqrt(n)
            interval = [mean-critical*se, mean+critical*se]
            exceedances = sum(abs(sum(sign*x for sign, x in zip(signs, count_differences))) >= abs(sum(count_differences))
                              for signs in itertools.product((-1, 1), repeat=n))
            record = dict(baseline_counts=base_counts, selected_counts=selected_counts,
                          baseline_mean_percent=100*statistics.mean(base_counts)/denominator,
                          selected_mean_percent=100*statistics.mean(selected_counts)/denominator,
                          paired_mean_pp=mean, paired_median_pp=statistics.median(difference_pp),
                          paired_range_pp=[min(difference_pp), max(difference_pp)],
                          standard_error_pp=se, critical_t=critical, confidence=.975,
                          ci_pp=interval, wins=sum(value > 0 for value in count_differences),
                          ties=count_differences.count(0), losses=sum(value < 0 for value in count_differences),
                          sign_flip_exceedances=exceedances, sign_flip_total=2**n,
                          sign_flip_p=exceedances/2**n,
                          sign_flip_p_bonferroni=min(1., family*exceedances/2**n),
                          per_seed_pp=difference_pp)
            published = saved_summary['contrasts']['selected_vs_baseline'][summary_name]
            for key, other in [('paired_mean_pp', 'mean'), ('standard_error_pp', 'standard_error'),
                               ('critical_t', 'critical_t'), ('sign_flip_p', 'sign_flip_p'),
                               ('wins', 'wins'), ('ties', 'ties'), ('losses', 'losses')]:
                assert math.isclose(record[key], published[other], rel_tol=1e-13, abs_tol=1e-13), (endpoint, key)
            assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(interval, published['ci']))
            assert difference_pp == published['per_seed']
            for policy_id, expected_mean in [(baseline, record['baseline_mean_percent']), (candidate, record['selected_mean_percent'])]:
                arm = next(arm for arm in saved_summary['primary'] if arm['policy_id'] == policy_id)
                assert math.isclose(arm['id_accuracy' if endpoint == 'ID' else 'ood_accuracy']['mean'], expected_mean)
            result[endpoint] = record
    ood_pass = result['OOD']['paired_mean_pp'] > 2 and result['OOD']['ci_pp'][0] > 0
    id_noninferior = result['ID']['ci_pp'][0] > -2
    clear_harm = result['OOD']['ci_pp'][1] < 0 or result['ID']['ci_pp'][1] < -2
    status = 'PASS' if ood_pass and id_noninferior else 'FAIL' if clear_harm else 'UNCERTAIN'
    decision = dict(ood_gain_condition=ood_pass, id_noninferiority_condition=id_noninferior,
                    clear_harm=clear_harm, criteria_met=ood_pass and id_noninferior, status=status)
    saved_decision = saved_summary['decisions']['selected_vs_baseline']
    assert all(saved_decision[key] == value for key, value in decision.items())
    output = dict(checked_at=datetime.now(timezone.utc).isoformat(), status='PASS',
                  method='Standalone integer-TSV calculation with statistics.stdev and scipy t quantile; existing NPZ predictions recounted. No experiment module imports, model inference, or generated Test data.',
                  seeds=seeds, test_n=denominator, family_size=family, results=result, decision=decision,
                  serialized_prediction_counts_rechecked=recounted,
                  discovery_row_hashes_rechecked=600, confirmation_row_hashes_rechecked=20,
                  checkpoint_file_hashes_rechecked=len(evaluation_lock['weights']),
                  source_hashes=protocol['source_hashes'],
                  evidence_hashes={name:sha(name) for name in ['protocol.json', 'selection.json', 'confirmation_lock.json',
                                   'analyze_retention.py', 'summary/confirmation/evaluation_lock.json',
                                   'summary/confirmation/primary.tsv', 'summary/confirmation/test_predictions.npz',
                                   'summary/confirmation/summary.json', 'independent_statistics_check.py']},
                  report_checked=False, report_note='No report existed when this count/lock audit was performed.')
    with (ROOT/'independent_statistics_check.json').open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    check()
