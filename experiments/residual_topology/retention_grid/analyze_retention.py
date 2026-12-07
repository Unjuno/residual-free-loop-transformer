"""Audit the complete retention grid, freeze validation selection, then test once.

Run from the experiment directory, after the corresponding training stage:
  python analyze_retention.py --stage discovery
  python analyze_retention.py --stage confirmation

The replication unit is a training seed. Reused prefixes and fixed evaluation
examples are not counted as independent observations. Failure rows are retained.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import t

import pilot
import retention as r


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_new_json(path, value):
    """Refuse overwriting a previous selection or evaluation lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def write_jsonl(path, values):
    with Path(path).open('x') as handle:
        for value in values:
            handle.write(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')


def pct(metric):
    return 100.0 * metric[0] / metric[1]


def describe(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return dict(n=0, mean=None, median=None, minimum=None, maximum=None,
                    sample_sd=None, standard_error=None)
    return dict(n=int(len(values)), mean=float(values.mean()),
                median=float(np.median(values)), minimum=float(values.min()),
                maximum=float(values.max()),
                sample_sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                standard_error=float(values.std(ddof=1) / math.sqrt(len(values)))
                if len(values) > 1 else None)


def paired(values, family_size=1):
    """Paired t intervals and exact sign-flip sensitivity, in percentage points."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    assert n >= 2 and np.isfinite(values).all()
    alpha = .05 / family_size
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(n))
    critical = float(t.ppf(1 - alpha / 2, n - 1))
    half = critical * se
    signs = np.asarray(list(itertools.product((-1., 1.), repeat=n)))
    p = float(np.mean(np.abs(signs @ values / n) >= abs(mean) - 1e-12))
    return dict(n=int(n), unit='percentage points', mean=mean,
                ci=[mean-half, mean+half], confidence=1-alpha,
                family_size=family_size, familywise_alpha=.05,
                standard_error=se, critical_t=critical,
                degrees_of_freedom=n-1, per_seed=values.tolist(),
                wins=int(np.sum(values > 0)), ties=int(np.sum(values == 0)),
                losses=int(np.sum(values < 0)), sign_flip_p=p,
                sign_flip_p_bonferroni=min(1., family_size*p),
                sign_flip_assumption='paired effects sign-symmetric under null; sensitivity analysis')


def row_key(row):
    return row['task'], row['local'], row['seed'], row['policy_id']


def path_for(phase, task, local, seed, policy_id):
    return Path('runs') / phase / f'{task}_{local}_{seed}_{policy_id}.json'


def expected_jobs(phase, selected=None):
    if phase == 'discovery':
        return [(task, local, seed, tuple(r.POLICY_MAP)) for task, local, seed in
                itertools.product(('addition', 'memory'), (0, 1), r.GRID_SEEDS)]
    assert selected in r.POLICY_MAP
    arms = tuple(dict.fromkeys((r.BASELINE, r.FULL_RESET, selected)))
    return [('addition', 0, seed, arms) for seed in r.CONFIRM_SEEDS]


def stream_hashes(task, seed, max_steps):
    rng = np.random.default_rng(700000 + seed)
    chain = hashlib.sha256()
    hashes = {0: chain.hexdigest()}
    for step in range(1, max_steps + 1):
        batch = pilot.sample(rng, pilot.BATCH, task)
        chain.update(bytes.fromhex(pilot.digest(batch)))
        hashes[step] = chain.hexdigest()
    return hashes


def check_gates_and_events(row, prefix_failed=False):
    previous = None
    gate_steps = []
    for check in row['checks']:
        step, monitor = check['step'], check['monitor']
        assert step in (300, 600, 900, 1200, 1500)
        improvement = None if previous is None else (previous[2]-monitor[2])/max(previous[2], 1e-12)
        assert improvement == check['improvement']
        expected = (600 <= step <= 1500 and improvement is not None
                    and improvement < .05 and monitor[0] / monitor[1] < .95)
        assert expected == check['gate']
        if expected:
            gate_steps.append(step)
        previous = monitor
    first = gate_steps[0] if gate_steps else None
    assert first == row['first_trigger']
    expected_events = [] if row['policy_id'] == r.BASELINE or prefix_failed else gate_steps
    assert [event['step'] for event in row['events']] == expected_events
    for event in row['events']:
        before, after = event['before'], event['after']
        for name, fraction in [('m_norm', row['retain_m']), ('v_norm', row['retain_v'])]:
            expected = before[name] * fraction
            assert math.isclose(after[name], expected, rel_tol=1e-6, abs_tol=1e-12), (row_key(row), name)
        assert after['step'] == ([0] if row['reset_counter'] else before['step'])


def audit_phase(phase, selected=None, recompute_validation=True):
    """Check every logical cell; cache identical checkpoint inference, never seeds."""
    lock = r.check_source_lock()
    assert lock['policies'] == r.POLICIES
    assert lock['grid_seeds'] == list(r.GRID_SEEDS)
    assert lock['confirm_seeds'] == list(r.CONFIRM_SEEDS)
    assert lock['splits'] == r.SPLITS
    assert lock['steps'] == r.STEPS
    preflight = json.loads(Path('preflight.json').read_text())
    assert len(preflight['policy_cases']) == 50
    assert {case['policy_id'] for case in preflight['policy_cases']} == set(r.POLICY_MAP)
    for case in preflight['policy_cases']:
        assert all(case[key] == value for key, value in r.POLICY_MAP[case['policy_id']].items())
        assert case['weights_unchanged'] and case['state_tensors_checked'] > 0
    assert preflight['full_reset_fresh_step_equal']
    assert len(preflight['branch_cases']) == 3
    assert all(case['bitwise_identical'] for case in preflight['branch_cases'])
    jobs = expected_jobs(phase, selected)
    expected_paths = {path_for(phase, task, local, seed, policy_id)
                      for task, local, seed, policies in jobs for policy_id in policies}
    observed_paths = set((Path('runs') / phase).glob('*.json'))
    assert observed_paths == expected_paths, dict(
        missing=sorted(map(str, expected_paths-observed_paths)),
        unexpected=sorted(map(str, observed_paths-expected_paths)))
    rows, panels, hashes = [], [], {}
    streams, initial_digests, checkpoint_hashes, inference_cache = {}, {}, {}, {}
    logical_validation_comparisons = unique_validation_inferences = no_trigger_cells = 0
    logical_checkpoint_checks = events_checked = prefix_failure_panels = 0
    for task, local, seed, policy_ids in jobs:
        panel_path = Path('prefixes') / phase / f'{task}_{local}_{seed}.complete.json'
        panel = json.loads(panel_path.read_text())
        assert (panel['phase'], panel['task'], panel['local'], panel['seed']) == (phase, task, local, seed)
        assert panel['policy_ids'] == list(policy_ids)
        assert panel['logical_cells'] == len(policy_ids)
        panels.append(panel)
        prefix_path = panel_path.with_name(f'{task}_{local}_{seed}.pt')
        snapshot = torch.load(prefix_path, weights_only=True)
        assert snapshot['source_hashes'] == lock['source_hashes']
        assert snapshot['prefix_steps'] == panel['prefix_steps']
        assert snapshot['first_trigger'] == panel['first_trigger']
        prefix_failure_panels += int(snapshot['prefix_failure'] is not None)
        expected_initial = initial_digests.get((local, seed))
        if expected_initial is None:
            torch.manual_seed(seed)
            initial_model = pilot.Model('A', local, 'native')
            expected_initial = pilot.digest(initial_model.parameters())
            initial_digests[local, seed] = expected_initial
        assert snapshot['initial'] == expected_initial
        if (task, seed) not in streams:
            streams[task, seed] = stream_hashes(task, seed, r.STEPS)
        expected_streams = streams[task, seed]
        assert r.stream_digest(snapshot['batch_digests']) == expected_streams[snapshot['prefix_attempted_updates']]
        _, val, ood = r.get_sets(phase, task)
        group = []
        for policy_id in policy_ids:
            path = path_for(phase, task, local, seed, policy_id)
            row = json.loads(path.read_text())
            assert row_key(row) == (task, local, seed, policy_id)
            assert row['phase'] == phase
            assert all(row[key] == value for key, value in r.POLICY_MAP[policy_id].items())
            assert row['params'] == lock['params'] == 51424
            assert row['initial'] == expected_initial
            assert row['first_trigger'] == panel['first_trigger']
            assert row['prefix_steps'] == panel['prefix_steps']
            assert 0 <= row['steps'] <= r.STEPS
            assert row['stream'] == expected_streams[row['stream_batches']]
            assert row['branch_completed_updates'] == row['steps']-row['prefix_steps']
            assert row['stream_batches'] == snapshot['prefix_attempted_updates']+row['branch_attempted_updates']
            assert row['branch_attempted_updates'] >= row['branch_completed_updates']
            check_gates_and_events(row, snapshot['prefix_failure'] is not None)
            events_checked += len(row['events'])
            hashes[str(path)] = r.sha(path)
            if row['failure'] is None:
                assert row['steps'] == r.STEPS
                assert row['curve'][-1]['step'] == r.STEPS
                assert [point['step'] for point in row['curve']] == list(range(300, r.STEPS+1, 300))
                weight_path = Path(row['weight_path'])
                assert not weight_path.is_absolute() and '..' not in weight_path.parts
                if weight_path not in checkpoint_hashes:
                    checkpoint_hashes[weight_path] = r.sha(weight_path)
                assert checkpoint_hashes[weight_path] == row['weight_sha256']
                logical_checkpoint_checks += 1
                cache_key = task, local, str(weight_path)
                if recompute_validation:
                    if cache_key not in inference_cache:
                        model = pilot.Model('A', local, 'native')
                        state = torch.load(weight_path, weights_only=True)
                        model.load_state_dict(state)
                        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
                        digest = pilot.digest(model.parameters())
                        metrics = dict(param_digest=digest, val=pilot.evaluate(model, val),
                                       ood=pilot.evaluate(model, ood) if ood is not None else None)
                        inference_cache[cache_key] = metrics
                        unique_validation_inferences += 1 + int(ood is not None)
                    metrics = inference_cache[cache_key]
                    assert metrics['param_digest'] == row['param_digest']
                    assert metrics['val'] == row['curve'][-1]['val']
                    assert metrics['ood'] == row['curve'][-1]['ood']
                    logical_validation_comparisons += 1 + int(ood is not None)
            else:
                assert not row.get('weight_path'), 'failed checkpoint cannot silently become a success'
            group.append(row)
        assert panel['logical_updates'] == sum(row['steps'] for row in group)
        assert panel['physical_updates'] == panel['prefix_steps']+sum(row['branch_completed_updates'] for row in group)
        assert panel['attempted_update_calls'] == snapshot['prefix_attempted_updates']+sum(row['branch_attempted_updates'] for row in group)
        assert panel['failures'] == sum(row['failure'] is not None for row in group)
        if panel['first_trigger'] is None and snapshot['prefix_failure'] is None:
            assert panel['prefix_steps'] == r.STEPS
            assert all(row['failure'] is None and not row['events'] for row in group)
            assert len({row['param_digest'] for row in group}) == 1
            no_trigger_cells += len(group)
        rows.extend(group)
    completion = json.loads(Path(f'{phase}_completion.json').read_text())
    totals = dict(panels=len(panels), logical_cells=len(rows),
                  logical_updates=sum(row['steps'] for row in rows),
                  physical_updates=sum(panel['physical_updates'] for panel in panels),
                  attempted_update_calls=sum(panel['attempted_update_calls'] for panel in panels),
                  failures=sum(row['failure'] is not None for row in rows))
    assert all(completion[key] == value for key, value in totals.items())
    audit = dict(phase=phase, audited_at=utc_now(), **totals,
                 planned_updates=len(rows)*r.STEPS,
                 completed_cells=sum(row['steps'] == r.STEPS and row['failure'] is None for row in rows),
                 unique_parameter_digests=len({row['param_digest'] for row in rows if row['failure'] is None}),
                 checkpoint_hash_comparisons=logical_checkpoint_checks,
                 distinct_checkpoint_files=len(checkpoint_hashes),
                 regenerated_training_streams=len(streams),
                 logical_stream_comparisons=len(rows),
                 recomputed_validation_metric_comparisons=logical_validation_comparisons,
                 distinct_validation_metric_inferences=unique_validation_inferences,
                 no_trigger_panels=sum(panel['first_trigger'] is None and panel['failures'] == 0
                                       for panel in panels),
                 prefix_failure_panels=prefix_failure_panels,
                 no_trigger_identical_cells=no_trigger_cells,
                 reset_events_checked=events_checked,
                 preflight_policy_cases=len(preflight['policy_cases']),
                 preflight_prefix_equivalence_cases=len(preflight['branch_cases']),
                 preflight_full_reset_fresh_optimizer=True,
                 preflight_physical_updates=preflight['physical_updates'],
                 prefix_hashes={str(Path('prefixes')/phase/f"{p['task']}_{p['local']}_{p['seed']}.pt"):
                                r.sha(Path('prefixes')/phase/f"{p['task']}_{p['local']}_{p['seed']}.pt") for p in panels},
                 source_hashes=lock['source_hashes'],
                 timing='prefix+own branch processing, excludes routine validation/cloning/IO; no speedup claim',
                 invocation_wall_seconds=completion['invocation_wall_seconds'])
    return rows, panels, hashes, audit


def grid_summary(rows):
    lookup = {row_key(row): row for row in rows}
    summary = []
    for task, local in itertools.product(('memory', 'addition'), (0, 1)):
        base = [lookup[task, local, seed, r.BASELINE] for seed in r.GRID_SEEDS]
        for policy_id, policy in r.POLICY_MAP.items():
            group = [lookup[task, local, seed, policy_id] for seed in r.GRID_SEEDS]
            good = [row for row in group if row['failure'] is None]
            record = dict(task=task, local=local, **policy, seeds=list(r.GRID_SEEDS),
                          n_completed=len(good), n_failed=len(group)-len(good),
                          failure_seeds=[row['seed'] for row in group if row['failure'] is not None],
                          id_correct=[row['curve'][-1]['val'][0] if row['failure'] is None else None for row in group],
                          ood_correct=[row['curve'][-1]['ood'][0] if row['failure'] is None else None for row in group]
                          if task == 'addition' else None,
                          id_accuracy=describe([pct(row['curve'][-1]['val']) for row in good]),
                          ood_accuracy=describe([pct(row['curve'][-1]['ood']) for row in good])
                          if task == 'addition' else None,
                          reset_events=[len(row['events']) for row in group],
                          triggered_seeds=sum(bool(row['events']) for row in group),
                          eligible_gate_seeds=sum(row['first_trigger'] is not None for row in group),
                          timing_seconds=describe([row['seconds'] for row in good]),
                          clipping_counts=[row['clips'] for row in group],
                          paired_id_vs_baseline=None, paired_ood_vs_baseline=None)
            if len(good) == len(group) and all(row['failure'] is None for row in base):
                record['paired_id_vs_baseline'] = paired(
                    [pct(row['curve'][-1]['val'])-pct(b['curve'][-1]['val']) for row, b in zip(group, base)])
                if task == 'addition':
                    record['paired_ood_vs_baseline'] = paired(
                        [pct(row['curve'][-1]['ood'])-pct(b['curve'][-1]['ood']) for row, b in zip(group, base)])
            summary.append(record)
    return summary


def select_policy(summary, row_hashes):
    group = [value for value in summary if value['task'] == 'addition' and value['local'] == 0]
    base = next(value for value in group if value['policy_id'] == r.BASELINE)
    eligible = []
    if base['n_failed'] == 0:
        for value in group:
            if (value['policy_id'] != r.BASELINE and value['n_failed'] == 0
                    and value['id_accuracy']['mean'] >= base['id_accuracy']['mean']-2
                    and value['ood_accuracy']['mean'] > base['ood_accuracy']['mean']):
                eligible.append(value)
    eligible.sort(key=lambda value: (-sum(value['ood_correct']), -sum(value['id_correct']), value['policy_id']))
    chosen = eligible[0]['policy_id'] if eligible else None
    return dict(selected_policy_id=chosen,
                selected_policy=r.POLICY_MAP[chosen] if chosen is not None else None,
                locked_at=utc_now(), protocol_sha256=r.sha('protocol.json'),
                analysis_source_sha256=r.sha(__file__), discovery_row_hashes=row_hashes,
                selection_task='addition', selection_local=0,
                selection_seeds=list(r.GRID_SEEDS),
                baseline=base, eligible_policy_ids=[value['policy_id'] for value in eligible],
                selected_discovery_summary=eligible[0] if eligible else None,
                selection_rule='all3 finite/completed; ID mean>=baseline-2pp; OOD mean>baseline; OOD correct descending, ID correct descending, policy_id lexical ascending',
                no_candidate_reason=None if eligible else 'no eligible validation improvement, or invalid baseline',
                tests_generated=False, confirmation_started=False,
                confirm_seeds=list(r.CONFIRM_SEEDS),
                family_size=2 if chosen == r.FULL_RESET else 4 if chosen is not None else 0)


def write_grid_tables(out, rows, summary):
    write_jsonl(out/'raw_runs.jsonl', rows)
    with (out/'all_cells.tsv').open('x') as handle:
        columns = ['task', 'local', 'seed', 'policy_id', 'retain_m', 'retain_v', 'reset_counter',
                   'steps', 'failure', 'id_correct_512', 'ood_correct_512', 'reset_events',
                   'first_trigger', 'seconds', 'prefix_steps', 'param_digest', 'weight_path']
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            value = {key: row.get(key) for key in columns}
            value.update(id_correct_512=row['curve'][-1]['val'][0] if row['failure'] is None else None,
                         ood_correct_512=row['curve'][-1]['ood'][0]
                         if row['failure'] is None and row['task'] == 'addition' else None,
                         reset_events=len(row['events']))
            writer.writerow(value)
    with (out/'grid_summary.tsv').open('x') as handle:
        columns = ['task', 'local', 'policy_id', 'retain_m', 'retain_v', 'reset_counter',
                   'n_completed', 'n_failed', 'id_mean', 'id_median', 'id_minimum', 'id_maximum',
                   'ood_mean', 'ood_median', 'ood_minimum', 'ood_maximum',
                   'id_delta_mean', 'ood_delta_mean', 'reset_events', 'triggered_seeds',
                   'eligible_gate_seeds', 'seconds_median', 'seconds_minimum', 'seconds_maximum']
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in summary:
            value = {key: row.get(key) for key in columns}
            for metric, source in [('id', 'id_accuracy'), ('ood', 'ood_accuracy')]:
                for stat in ('mean', 'median', 'minimum', 'maximum'):
                    value[f'{metric}_{stat}'] = row[source][stat] if row[source] else None
                diff = row[f'paired_{metric}_vs_baseline']
                value[f'{metric}_delta_mean'] = diff['mean'] if diff else None
            value['reset_events'] = ','.join(map(str, row['reset_events']))
            for stat in ('median', 'minimum', 'maximum'):
                value[f'seconds_{stat}'] = row['timing_seconds'][stat]
            writer.writerow(value)
    with (out/'counts.tsv').open('x') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['task', 'local', 'policy_id', 'seeds', 'id_correct_512', 'ood_correct_512', 'reset_events'])
        for row in summary:
            writer.writerow([row['task'], row['local'], row['policy_id'],
                             ','.join(map(str, row['seeds'])), ','.join(map(str, row['id_correct'])),
                             ','.join(map(str, row['ood_correct'])) if row['ood_correct'] is not None else '-',
                             ','.join(map(str, row['reset_events']))])


def discover():
    assert not Path('selection.json').exists(), 'selection already frozen; do not overwrite'
    assert not Path('confirmation_lock.json').exists(), 'cannot select after confirmation starts'
    assert not Path('summary/confirmation/evaluation_lock.json').exists()
    rows, panels, row_hashes, audit = audit_phase('discovery')
    assert len(rows) == 600
    summary = grid_summary(rows)
    selection = select_policy(summary, row_hashes)
    out = Path('summary/discovery')
    out.mkdir(parents=True, exist_ok=False)
    write_grid_tables(out, rows, summary)
    write_new_json(out/'summary.json', dict(audit=audit, grid=summary,
                                           selected_policy_id=selection['selected_policy_id'],
                                           inference_status='exploratory validation; no confirmatory claims'))
    write_new_json(out/'audit.json', audit)
    write_new_json('selection.json', selection)
    print(json.dumps(dict(audit=audit, selected_policy_id=selection['selected_policy_id'],
                          selected=selection['selected_discovery_summary'],
                          eligible_count=len(selection['eligible_policy_ids'])), indent=2), flush=True)


def fingerprints(batch):
    """Exact ordered visible input bytes; deliberately exclude labels."""
    size = len(batch[-1])
    parts = [tensor.numpy().reshape(size, -1).view(np.uint8).reshape(size, -1)
             for tensor in batch[:-1]]
    joined = np.concatenate(parts, axis=1)
    return {hashlib.sha256(row.tobytes()).digest() for row in joined}


def exact_input_overlap(sets):
    refs = {key: fingerprints(batch) for key, batch in sets.items()}
    pair_overlaps = {f'{a}:{b}': len(refs[a] & refs[b])
                     for a, b in itertools.combinations(refs, 2)}
    within = {name: len(batch[-1])-len(refs[name]) for name, batch in sets.items()}
    train_overlaps = {phase: {name: 0 for name in sets} for phase in ('discovery', 'confirmation')}
    for phase, seeds in [('discovery', r.GRID_SEEDS), ('confirmation', r.CONFIRM_SEEDS)]:
        for seed in seeds:
            rng = np.random.default_rng(700000+seed)
            for _ in range(r.STEPS):
                batch = fingerprints(pilot.sample(rng, pilot.BATCH, 'addition'))
                for name, reference in refs.items():
                    train_overlaps[phase][name] += len(batch & reference)
    return dict(evaluation_pair_exact_overlap=pair_overlaps,
                evaluation_within_split_duplicates=within,
                training_batch_overlap_counts=train_overlaps,
                limitations='ordered visible inputs only; does not exclude permutation-equivalent or semantically equivalent examples')


def test_evaluate(model, batch):
    with torch.no_grad():
        logits = torch.cat([model(tuple(v[i:i+64] for v in batch))
                            for i in range(0, len(batch[-1]), 64)])
    prediction = logits.argmax(-1).numpy()
    target = batch[-1].numpy()
    return [int(np.sum(prediction == target)), len(target),
            float(F.cross_entropy(logits, batch[-1]))], prediction


def decision(contrasts):
    id_stat, ood_stat = contrasts['test'], contrasts['ood_test']
    ood_pass = ood_stat['mean'] > 2 and ood_stat['ci'][0] > 0
    id_pass = id_stat['ci'][0] > -2
    passed = ood_pass and id_pass
    clear_harm = ood_stat['ci'][1] < 0 or id_stat['ci'][1] < -2
    return dict(status='PASS' if passed else 'FAIL' if clear_harm else 'UNCERTAIN',
                criteria_met=passed, ood_gain_condition=ood_pass,
                id_noninferiority_condition=id_pass, clear_harm=clear_harm,
                rule='OOD mean>2pp and adjusted lower>0; ID adjusted lower>-2pp',
                interpretation='Failure to meet criteria is not proof of equivalence.')


def confirm():
    selection = json.loads(Path('selection.json').read_text())
    assert selection['analysis_source_sha256'] == r.sha(__file__), 'analysis source changed after selection'
    assert selection['protocol_sha256'] == r.sha('protocol.json')
    for path, digest in selection['discovery_row_hashes'].items():
        assert r.sha(path) == digest
    chosen = selection['selected_policy_id']
    if chosen is None:
        print('No eligible discovery candidate; confirmation was skipped.', flush=True)
        return
    assert chosen in r.POLICY_MAP
    lock = json.loads(Path('confirmation_lock.json').read_text())
    assert lock['selection_sha256'] == r.sha('selection.json')
    assert lock['protocol_sha256'] == r.sha('protocol.json')
    assert lock['jobs'] == [['confirmation', task, local, seed, list(policies)]
                            for task, local, seed, policies in expected_jobs('confirmation', chosen)]
    rows, panels, row_hashes, audit = audit_phase('confirmation', chosen)
    arms = tuple(dict.fromkeys((r.BASELINE, r.FULL_RESET, chosen)))
    assert len(rows) == len(arms)*len(r.CONFIRM_SEEDS)
    out = Path('summary/confirmation')
    out.mkdir(parents=True, exist_ok=False)
    if audit['failures']:
        write_new_json(out/'audit.json', audit)
        write_new_json(out/'summary.json', dict(audit=audit, selected_policy_id=chosen,
                                               status='UNCERTAIN',
                                               reason='At least one prespecified training failed; no Test evaluation and no PASS.',
                                               test_models=0))
        write_jsonl(out/'raw_runs.jsonl', rows)
        print('Confirmation training failure retained; inference blocked.', flush=True)
        return
    family_size = 2 if chosen == r.FULL_RESET else 4
    assert selection['family_size'] == family_size
    write_new_json(out/'evaluation_lock.json', dict(
        created_at=utc_now(), selection_sha256=r.sha('selection.json'),
        protocol_sha256=r.sha('protocol.json'), confirmation_lock_sha256=r.sha('confirmation_lock.json'),
        analysis_source_sha256=r.sha(__file__), confirmation_row_hashes=row_hashes,
        weights={row['weight_path']: row['weight_sha256'] for row in rows},
        selected_policy_id=chosen, family_size=family_size, test_seed=r.SPLITS['confirmation']['test'],
        ood_test_seed=r.SPLITS['confirmation']['ood_test'], test_n=2048,
        endpoint_contrasts=['selected-baseline:ID', 'selected-baseline:OOD']+
        (['selected-full_reset:ID', 'selected-full_reset:OOD'] if family_size == 4 else []),
        test_generated_before_lock=False))
    sets = {}
    for phase in ('discovery', 'confirmation'):
        for name in ('monitor', 'val', 'ood_val'):
            sets[f'{phase}_{name}'] = pilot.sample(np.random.default_rng(r.SPLITS[phase][name]),
                                                   128 if name == 'monitor' else 512,
                                                   'addition', name == 'ood_val')
    for name in ('test', 'ood_test'):
        sets[name] = pilot.sample(np.random.default_rng(r.SPLITS['confirmation'][name]),
                                 2048, 'addition', name == 'ood_test')
    overlap = exact_input_overlap(sets)
    predictions = {name+'_target': sets[name][-1].numpy() for name in ('test', 'ood_test')}
    cache = {}
    test_inferences = 0
    for row in rows:
        weight_path = row['weight_path']
        if weight_path not in cache:
            model = pilot.Model('A', 0, 'native')
            model.load_state_dict(torch.load(weight_path, weights_only=True))
            assert pilot.digest(model.parameters()) == row['param_digest']
            cache[weight_path] = {name: test_evaluate(model, sets[name]) for name in ('test', 'ood_test')}
            test_inferences += 2
        for name in ('test', 'ood_test'):
            metric, predicted = cache[weight_path][name]
            assert metric[0] == int(np.sum(predicted == predictions[name+'_target']))
            row[name] = list(metric)
            predictions[f"{row['seed']}_{row['policy_id']}_{name}"] = predicted
    np.savez_compressed(out/'test_predictions.npz', **predictions)
    # Reopen the serialized predictions so reported counts are checked from saved bytes.
    with np.load(out/'test_predictions.npz', allow_pickle=False) as saved:
        for row in rows:
            for name in ('test', 'ood_test'):
                predicted = saved[f"{row['seed']}_{row['policy_id']}_{name}"]
                assert row[name][0] == int(np.sum(predicted == saved[name+'_target']))
    lookup = {row_key(row): row for row in rows}
    primary = []
    for policy_id in arms:
        group = [lookup['addition', 0, seed, policy_id] for seed in r.CONFIRM_SEEDS]
        primary.append(dict(policy_id=policy_id, policy=r.POLICY_MAP[policy_id],
                            seeds=list(r.CONFIRM_SEEDS),
                            id_correct=[row['test'][0] for row in group],
                            ood_correct=[row['ood_test'][0] for row in group],
                            id_accuracy=describe([pct(row['test']) for row in group]),
                            ood_accuracy=describe([pct(row['ood_test']) for row in group]),
                            reset_events=[len(row['events']) for row in group],
                            trigger_count=sum(row['first_trigger'] is not None for row in group),
                            timing_seconds=describe([row['seconds'] for row in group])))
    contrasts, decisions = {}, {}
    for comparator_name, comparator in [('baseline', r.BASELINE), ('full_reset', r.FULL_RESET)]:
        if comparator == chosen:
            continue
        values = {}
        for name in ('test', 'ood_test'):
            values[name] = paired([pct(lookup['addition', 0, seed, chosen][name])-
                                   pct(lookup['addition', 0, seed, comparator][name])
                                   for seed in r.CONFIRM_SEEDS], family_size)
        contrasts[f'selected_vs_{comparator_name}'] = values
        decisions[f'selected_vs_{comparator_name}'] = decision(values)
    audit.update(test_logical_models=len(rows), distinct_test_models=len(cache),
                 test_count_comparisons=2*len(rows), distinct_test_metric_inferences=test_inferences,
                 test_prediction_sha256=r.sha(out/'test_predictions.npz'),
                 test_hashes={name: pilot.digest(sets[name]) for name in ('test', 'ood_test')},
                 overlap=overlap, analysis_source_sha256=r.sha(__file__))
    result = dict(audit=audit, selected_policy_id=chosen, family_size=family_size,
                  primary=primary, contrasts=contrasts, decisions=decisions,
                  adoption_criteria_met=all(value['criteria_met'] for value in decisions.values()),
                  limitations=['Fixed finite synthetic tasks and model.', 'Ten training seeds with fixed common Test examples.',
                               'The t intervals assume suitable sampling behavior; sign-flip requires sign symmetry.',
                               'Validation selection is exploratory; only fresh confirmation supports confirmation claims.',
                               'Adaptive gates may diverge after the first action.',
                               'Exact-input overlap audit does not establish semantic novelty.'])
    write_new_json(out/'summary.json', result)
    write_new_json(out/'audit.json', audit)
    write_jsonl(out/'raw_runs.jsonl', rows)
    with (out/'primary.tsv').open('x') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['policy_id', 'seeds', 'id_test_correct_2048', 'ood_test_correct_2048', 'reset_events'])
        for value in primary:
            writer.writerow([value['policy_id'], ','.join(map(str, value['seeds'])),
                             ','.join(map(str, value['id_correct'])), ','.join(map(str, value['ood_correct'])),
                             ','.join(map(str, value['reset_events']))])
    print(json.dumps(dict(audit=audit, primary=primary, contrasts=contrasts,
                          decisions=decisions), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('discovery', 'confirmation'), required=True)
    args = parser.parse_args()
    pilot.worker()
    if args.stage == 'discovery':
        discover()
    else:
        confirm()


if __name__ == '__main__':
    main()
