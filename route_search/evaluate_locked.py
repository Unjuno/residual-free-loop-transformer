#!/usr/bin/env python3
"""Lock Validation selection, then evaluate untouched stage-specific Test sets.

This module never trains a model or changes frozen training source. Lock and
verify modes do not generate Test examples. Selection JSON and its SHA-256
sidecar are write-once; existing artifacts are never silently overwritten.

    python evaluate_locked.py --blocks 2 --mode lock
    python evaluate_locked.py --blocks 2 --mode verify
    python evaluate_locked.py --blocks 2 --mode evaluate
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

import train_routes as tr

ROOT = Path(__file__).resolve().parent
EXPECTED_ROUTES = {2: 28, 3: 617, 4: 19069}
SCHEMA = 'residual-free-route-selection-v1'
TEST_SCHEMA = 'residual-free-route-test-v1'


def _utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _read_json(path):
    def reject_constant(value):
        raise ValueError(f'Non-finite JSON value in {path}: {value}')
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def _json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def _write_once(path, data):
    """Atomically publish complete bytes, refusing to replace existing files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix=path.name+'.', suffix='.tmp',
                                         dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _configure_torch():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def _lock_path(blocks):
    return ROOT/f'selection_lock_n{blocks}.json'


def _sidecar(path):
    return Path(str(path)+'.sha256')


def _sha_file_stream(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _check_protocol(jobs_path, protocol_path, blocks):
    """Validate the complete frozen manifest while retaining only this stage.

    The global ID set and counts cover every line, including other stages.
    Unselected job dictionaries are discarded immediately; the file's byte
    hash is accumulated during the same streaming pass.
    """
    if blocks not in EXPECTED_ROUTES:
        raise ValueError('Unknown physical-block stage.')
    jobs_path, protocol_path = Path(jobs_path), Path(protocol_path)
    frozen = _read_json(protocol_path)
    if frozen.get('protocol') != tr.PROTOCOL:
        raise RuntimeError('Current protocol differs from protocol_lock.json.')
    if frozen.get('source_sha256') != tr.source_hashes():
        raise RuntimeError('Frozen training source hashes do not match current files.')
    if frozen.get('manifest_sha256') != _sha_file_stream(ROOT/'residual_free_routes_19714.jsonl'):
        raise RuntimeError('Route manifest differs from the frozen protocol.')
    jobs, seen = [], set()
    total, digest = 0, hashlib.sha256()
    tasks = set(tr.PROTOCOL['tasks'])
    scope_counts = {'discovery': 0, 'control': 0}
    stage_counts = {(stage, task, scope): 0 for stage in EXPECTED_ROUTES
                    for task in tasks for scope in scope_counts}
    with jobs_path.open('rb') as handle:
        for raw_line in handle:
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            job = json.loads(raw_line)
            ident = job.get('job_id')
            if not isinstance(ident, str) or not ident or ident in seen:
                raise RuntimeError('Invalid or duplicate job ID in the complete manifest.')
            seen.add(ident)
            stage, task, scope = job.get('physical_blocks'), job.get('task'), job.get('scope')
            if stage not in EXPECTED_ROUTES or task not in tasks or scope not in scope_counts:
                raise RuntimeError(f'Unexpected stage/task/scope in the complete manifest: {ident}')
            if job.get('seed') != tr.PROTOCOL['discovery_seed']:
                raise RuntimeError(f'Unexpected discovery seed: {ident}')
            if job.get('residual_control') is not (scope == 'control'):
                raise RuntimeError(f'Residual-control flag disagrees with scope: {ident}')
            if job.get('block_calls') != 2*stage:
                raise RuntimeError(f'Block-call budget disagrees with stage: {ident}')
            total += 1
            scope_counts[scope] += 1
            stage_counts[(stage, task, scope)] += 1
            if stage == blocks:
                jobs.append(job)
    if digest.hexdigest() != frozen.get('jobs_sha256'):
        raise RuntimeError('Complete jobs.jsonl differs from the frozen protocol.')
    if total != frozen['job_count'] or len(seen) != total:
        raise RuntimeError('Job count or ID uniqueness does not match the protocol.')
    if (scope_counts['discovery'] != frozen['discovery_job_count']
            or scope_counts['control'] != frozen['control_job_count']):
        raise RuntimeError('Global discovery/control counts differ from the protocol.')
    for (stage, task, scope), count in stage_counts.items():
        expected = EXPECTED_ROUTES[stage] if scope == 'discovery' else 1
        if count != expected:
            raise RuntimeError(f'Global stage/task/scope count mismatch: n{stage} {task} {scope}')
    return frozen, jobs


def _stage_jobs(blocks, jobs):
    selected = [j for j in jobs if j['physical_blocks'] == blocks
                and j['scope'] in ('discovery', 'control')]
    tasks = set(tr.PROTOCOL['tasks'])
    for task in tasks:
        candidates = [j for j in selected if j['task'] == task and j['scope'] == 'discovery']
        controls = [j for j in selected if j['task'] == task and j['scope'] == 'control']
        if len(candidates) != EXPECTED_ROUTES[blocks] or len(controls) != 1:
            raise RuntimeError(f'Incomplete candidate/control manifest for n{blocks} {task}.')
        if any(j.get('residual_control') for j in candidates):
            raise RuntimeError('A discovery candidate enables residual_control.')
        if not controls[0].get('residual_control'):
            raise RuntimeError('Positive control is not a labelled residual control.')
    if any(j['task'] not in tasks or j['seed'] != tr.PROTOCOL['discovery_seed'] for j in selected):
        raise RuntimeError('Unexpected task or seed in the stage.')
    if len(selected) != 2*(EXPECTED_ROUTES[blocks]+1):
        raise RuntimeError('Unexpected total job count in the stage.')
    return sorted(selected, key=lambda j: j['job_id'])


def _validate_metric(metric, expected_n, description):
    if metric['n'] != expected_n or not 0 <= metric['correct'] <= expected_n:
        raise RuntimeError(f'Invalid sample/correct count: {description}')
    if abs(metric['accuracy']-metric['correct']/expected_n) > 1e-12:
        raise RuntimeError(f'Accuracy disagrees with correct count: {description}')
    if not math.isfinite(metric['loss']) or metric['loss'] < 0:
        raise RuntimeError(f'Invalid loss: {description}')


def _load_model_checkpoint(job, checkpoint_path, result):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    for key, expected in (('job', job), ('protocol', tr.PROTOCOL),
                          ('source_sha256', tr.source_hashes()),
                          ('step', tr.PROTOCOL['steps'])):
        if checkpoint.get(key) != expected:
            raise RuntimeError(f'Checkpoint {key} mismatch: {job["job_id"]}')
    c = tr.config_for(job)
    if checkpoint.get('config') != dataclasses.asdict(c):
        raise RuntimeError(f'Checkpoint config mismatch: {job["job_id"]}')
    if checkpoint['initial_parameter_sha256'] != result['initial_parameter_sha256']:
        raise RuntimeError(f'Checkpoint initial hash mismatch: {job["job_id"]}')
    if checkpoint['training_stream_chain'] != result['training_stream_chain']:
        raise RuntimeError(f'Checkpoint stream hash mismatch: {job["job_id"]}')
    torch.manual_seed(job['seed'])
    model = tr.RouteModel(c, job['stages'], residual=job.get('residual_control', False))
    if tr.params_hash(model) != result['initial_parameter_sha256']:
        raise RuntimeError(f'Initial parameters cannot be reproduced: {job["job_id"]}')
    model.load_state_dict(checkpoint['model'], strict=True)
    if tr.params_hash(model) != result['final_parameter_sha256']:
        raise RuntimeError(f'Final parameter hash mismatch: {job["job_id"]}')
    if sum(p.numel() for p in model.parameters()) != result['parameters']:
        raise RuntimeError(f'Parameter count mismatch: {job["job_id"]}')
    return model


def _expected_data_hashes(job):
    """Reconstruct training, Train-probe and Validation only; never Test."""
    c = tr.config_for(job)
    rng = np.random.default_rng(tr.PROTOCOL['train_rng_base']+c.seed)
    chain, first_batches = bytes(32), []
    for index in range(tr.PROTOCOL['steps']):
        batch = tr.sampler(c.task)(rng, c.batch, c)
        chain = hashlib.sha256(chain+tr.batch_digest(batch)).digest()
        if index < tr.PROTOCOL['train_probe_first_batches']:
            first_batches.append(batch)
    probe = tr.concat_batches(first_batches)
    val = tr.make_eval(c, tr.PROTOCOL['validation_seed'], tr.PROTOCOL['validation_n'])
    return {'training_stream_chain': chain.hex(),
            'training_probe_sha256': tr.batch_digest(probe).hex(),
            'validation_sha256': tr.batch_digest(val).hex()}


def _collect_completed(blocks, jobs_path, runs_dir, protocol_path):
    frozen, jobs = _check_protocol(jobs_path, protocol_path, blocks)
    jobs = _stage_jobs(blocks, jobs)
    runs_dir = Path(runs_dir).resolve()
    missing = [j['job_id'] for j in jobs if not (runs_dir/j['job_id']/'result.json').exists()]
    if missing:
        raise RuntimeError(f'Cannot lock: {len(missing)} of {len(jobs)} results missing; examples: {missing[:5]}')
    records, initial_by_seed, hashes_by_task = [], {}, {}
    for job in jobs:
        run = runs_dir/job['job_id']
        result_path, checkpoint_path = run/'result.json', run/'checkpoint.pt'
        if (run/'test_result.json').exists() or (run/'test_predictions.npz').exists():
            raise RuntimeError(f'Test artifacts exist before selection locking: {job["job_id"]}')
        result = _read_json(result_path)
        if result.get('status') != 'completed' or result.get('completed_updates') != tr.PROTOCOL['steps']:
            raise RuntimeError(f'Cannot lock: {job["job_id"]} did not finish all 3000 updates.')
        if result.get('job') != job or result.get('source_sha256') != frozen['source_sha256']:
            raise RuntimeError(f'Result job/source mismatch: {job["job_id"]}')
        if result.get('protocol') != tr.PROTOCOL or result.get('config') != dataclasses.asdict(tr.config_for(job)):
            raise RuntimeError(f'Result protocol/config mismatch: {job["job_id"]}')
        if result.get('test') != 'NOT_GENERATED_NOT_EVALUATED':
            raise RuntimeError(f'Unexpected Test state: {job["job_id"]}')
        recorded_job = _read_json(run/'job.json')
        if (recorded_job.get('job') != job or recorded_job.get('protocol') != tr.PROTOCOL
                or recorded_job.get('source_sha256') != frozen['source_sha256']):
            raise RuntimeError(f'Per-run job.json mismatch: {job["job_id"]}')
        _validate_metric(result['validation'], tr.PROTOCOL['validation_n'], job['job_id']+' Validation')
        _validate_metric(result['train_probe_in_sample'],
                         tr.PROTOCOL['batch']*tr.PROTOCOL['train_probe_first_batches'], job['job_id']+' Train')
        init_key = (job['physical_blocks'], job['seed'])
        initial_by_seed.setdefault(init_key, result['initial_parameter_sha256'])
        if initial_by_seed[init_key] != result['initial_parameter_sha256']:
            raise RuntimeError(f'Initial values differ within the paired stage: {job["job_id"]}')
        data_key = (job['task'], job['seed'])
        if data_key not in hashes_by_task:
            hashes_by_task[data_key] = _expected_data_hashes(job)
        for key, expected in hashes_by_task[data_key].items():
            if result.get(key) != expected:
                raise RuntimeError(f'{key} differs from regenerated common data: {job["job_id"]}')
        _load_model_checkpoint(job, checkpoint_path, result)
        predictions_path = run/'discovery_predictions.npz'
        if not predictions_path.exists():
            raise RuntimeError(f'Discovery predictions missing: {job["job_id"]}')
        records.append({
            'job_id': job['job_id'], 'job': job, 'run_dir': str(run),
            'result_path': str(result_path), 'result_sha256': tr.sha_file(result_path),
            'checkpoint_path': str(checkpoint_path), 'checkpoint_sha256': tr.sha_file(checkpoint_path),
            'job_file_sha256': tr.sha_file(run/'job.json'),
            'discovery_predictions_sha256': tr.sha_file(predictions_path),
            'initial_parameter_sha256': result['initial_parameter_sha256'],
            'final_parameter_sha256': result['final_parameter_sha256'],
            'training_stream_chain': result['training_stream_chain'],
            'training_probe_sha256': result['training_probe_sha256'], 'validation_sha256': result['validation_sha256'],
            'validation': result['validation'], 'train_probe_in_sample': result['train_probe_in_sample'],
            'parameters': result['parameters'], 'training_seconds': result['training_seconds'],
        })
    return frozen, records


def _ranking_key(entry):
    return (-entry['validation']['accuracy'], entry['validation']['loss'],
            entry['job']['max_serial_depth'], entry['job']['id'])


def test_spec(blocks):
    return {
        'id_base_seed': 2026120500+blocks, 'id_n': 4096,
        'memory_id_counts': [1], 'addition_id_counts': [1, 2, 3, 4], 'addition_id_n_per_count': 1024,
        'addition_ood_base_seed': 2026120500+blocks+1000000,
        'addition_ood_counts': [5, 6, 7], 'addition_ood_n_per_count': 1024,
        'count_seed_rule': 'make_eval uses base_seed + count * 104729', 'evaluation_batch_size': 128,
        'ood_role': 'Exploratory distribution-shift report, never candidate reselection.',
        'ci': 'Two-sided 95% Wilson interval conditional on this trained model; no seed-generalization claim. '
              'Pooled balanced-count interval is an approximation.',
    }


def create_lock(blocks, jobs_path=ROOT/'jobs.jsonl', runs_dir=ROOT/'runs',
                protocol_path=ROOT/'protocol_lock.json'):
    path = _lock_path(blocks)
    if path.exists() or _sidecar(path).exists():
        raise FileExistsError(f'Refuse to replace an existing selection lock: {path}. Use --mode verify.')
    if (ROOT/f'test_started_n{blocks}.json').exists():
        raise RuntimeError('Test-start record exists before locking; cannot declare untouched Test.')
    _configure_torch()
    frozen, records = _collect_completed(blocks, jobs_path, runs_dir, protocol_path)
    selected, rankings, secondary = {}, {}, {}
    fixed_word = ''.join(chr(65+i) for i in range(blocks))*2
    for task in tr.PROTOCOL['tasks']:
        candidates = sorted([e for e in records if e['job']['task'] == task
                             and e['job']['scope'] == 'discovery'], key=_ranking_key)
        serial = [e for e in candidates if e['job']['stages'] == [[fixed_word]]]
        controls = [e for e in records if e['job']['task'] == task
                    and e['job']['scope'] == 'control' and e['job']['stages'] == [[fixed_word]]]
        if len(serial) != 1 or len(controls) != 1:
            raise RuntimeError(f'Expected one fixed serial and one residual control for {task}.')
        selected[task] = {'selected_job_id': candidates[0]['job_id'], 'selected_route_id': candidates[0]['job']['id'],
                          'serial_baseline_job_id': serial[0]['job_id'], 'residual_control_job_id': controls[0]['job_id']}
        rankings[task] = [e['job_id'] for e in candidates]
        for rank, entry in enumerate(candidates, 1):
            entry['validation_rank'] = rank
        subgroup = [e for e in candidates if e['job']['has_path_revisit'] and not e['job']['duplicate_branch']]
        secondary[task] = {
            'selected_job_id': subgroup[0]['job_id'], 'selected_route_id': subgroup[0]['job']['id'],
            'validation_rank_within_subgroup': 1, 'subgroup_size': len(subgroup),
            'selection_population': 'has_path_revisit && !duplicate_branch', 'exploratory': True,
        }
    for entry in records:
        roles = selected[entry['job']['task']]
        entry['is_primary_candidate'] = entry['job_id'] == roles['selected_job_id']
        entry['is_secondary_revisit_candidate'] = entry['job_id'] == secondary[entry['job']['task']]['selected_job_id']
        entry.setdefault('validation_rank', None)
    lock = {
        'schema': SCHEMA, 'created_at_utc': _utc_now(), 'client_date': '2026-12-05',
        'blocks': blocks, 'seed': tr.PROTOCOL['discovery_seed'], 'completed_updates_per_job': tr.PROTOCOL['steps'],
        'discovery_job_count': EXPECTED_ROUTES[blocks]*2, 'control_job_count': 2,
        'runs_dir': str(Path(runs_dir).resolve()), 'jobs_path': str(Path(jobs_path).resolve()),
        'jobs_sha256': _sha_file_stream(jobs_path), 'protocol_lock_path': str(Path(protocol_path).resolve()),
        'protocol_lock_sha256': tr.sha_file(protocol_path), 'source_sha256': frozen['source_sha256'],
        'evaluation_source_sha256': tr.sha_file(__file__), 'selection_rule': list(tr.PROTOCOL['selection']),
        'selected_by_task': selected, 'rankings_by_task': rankings, 'secondary_revisit_candidates': secondary,
        'secondary_analysis_registration': 'Added during early discovery before any Test generation; '
            'exploratory subgroup selection, not a fully pre-training preregistration.',
        'test_spec': test_spec(blocks), 'jobs': records,
        'analysis_policy': {
            'primary': 'One overall Validation-selected candidate per task, compared with fixed serial '
                       'shared-weight route and local-residual positive control.',
            'all_candidate_test_table': 'Fixed descriptive report of every completed candidate; '
                                        'Test scores cannot alter candidate selection or ranks.',
            'secondary': 'Validation-selected revisiting nonduplicate-branch candidate per task; exploratory.',
            'seed_scope': 'One discovery seed. Seed robustness and mechanistic loop necessity are unconfirmed.',
            'thresholds': {'competence_accuracy': 0.95, 'improvement_vs_serial_pp': 5.0,
                           'noninferiority_vs_residual_pp': -2.0},
            'threshold_scope': 'Descriptive thresholds only in one-seed discovery; '
                               'no confirmatory PASS or multiple-testing claim.',
            'no_reselection_after_test': True,
        },
        'test_state_at_lock': 'NOT_GENERATED_NOT_EVALUATED',
    }
    payload = _json_bytes(lock)
    digest = hashlib.sha256(payload).hexdigest()
    _write_once(path, payload)
    _write_once(_sidecar(path), (digest+'  '+path.name+'\n').encode())
    return {'status': 'locked', 'path': str(path), 'sha256': digest,
            'discovery_jobs': lock['discovery_job_count'], 'controls': lock['control_job_count'],
            'selected_by_task': selected, 'secondary_revisit_candidates': secondary}


def load_verified_lock(blocks, jobs_path=ROOT/'jobs.jsonl', runs_dir=ROOT/'runs',
                       protocol_path=ROOT/'protocol_lock.json'):
    """Return verified lock dict without generating Test data.

    Byte-identical run archives may be relocated through runs_dir. Returned
    checkpoint/result paths reflect that location; hashes remain frozen.
    """
    path = _lock_path(blocks)
    if not path.exists() or not _sidecar(path).exists():
        raise RuntimeError('Selection lock and SHA-256 sidecar required before Test evaluation.')
    actual_hash = tr.sha_file(path)
    line = _sidecar(path).read_text().strip().split()
    if len(line) != 2 or line[0] != actual_hash or line[1] != path.name:
        raise RuntimeError('Selection lock SHA-256 sidecar does not match.')
    lock = _read_json(path)
    if lock.get('schema') != SCHEMA or lock.get('blocks') != blocks:
        raise RuntimeError('Selection lock schema/stage mismatch.')
    frozen, jobs = _check_protocol(jobs_path, protocol_path, blocks)
    jobs = _stage_jobs(blocks, jobs)
    if lock['jobs_sha256'] != _sha_file_stream(jobs_path) or lock['protocol_lock_sha256'] != tr.sha_file(protocol_path):
        raise RuntimeError('Job/protocol artifacts differ from selection lock.')
    if lock['source_sha256'] != frozen['source_sha256'] or lock['evaluation_source_sha256'] != tr.sha_file(__file__):
        raise RuntimeError('Training or evaluation source changed after selection lock.')
    if lock['test_spec'] != test_spec(blocks) or not lock['analysis_policy']['no_reselection_after_test']:
        raise RuntimeError('Frozen Test specification or reselection policy changed.')
    by_id = {j['job_id']: j for j in jobs}
    if len(lock['jobs']) != len(jobs) or {e['job_id'] for e in lock['jobs']} != set(by_id):
        raise RuntimeError('Selection lock does not cover exactly the stage manifest.')
    for entry in lock['jobs']:
        if entry['job'] != by_id[entry['job_id']]:
            raise RuntimeError(f'Locked job differs from manifest: {entry["job_id"]}')
        entry['_recorded_artifact_paths'] = {
            key: entry[key] for key in ('run_dir', 'result_path', 'checkpoint_path')}
        run = Path(runs_dir).resolve()/entry['job_id']
        paths = {'result_sha256': run/'result.json', 'checkpoint_sha256': run/'checkpoint.pt',
                 'job_file_sha256': run/'job.json', 'discovery_predictions_sha256': run/'discovery_predictions.npz'}
        for name, artifact in paths.items():
            if not artifact.exists() or tr.sha_file(artifact) != entry[name]:
                raise RuntimeError(f'{name} changed after selection lock: {entry["job_id"]}')
        entry.update(run_dir=str(run), result_path=str(run/'result.json'), checkpoint_path=str(run/'checkpoint.pt'))
    fixed_word = ''.join(chr(65+i) for i in range(blocks))*2
    for task in tr.PROTOCOL['tasks']:
        candidates = sorted([e for e in lock['jobs'] if e['job']['task'] == task
                             and e['job']['scope'] == 'discovery'], key=_ranking_key)
        expected_ranks = [e['job_id'] for e in candidates]
        if lock['rankings_by_task'][task] != expected_ranks or lock['selected_by_task'][task]['selected_job_id'] != expected_ranks[0]:
            raise RuntimeError('Locked primary selection differs from Validation rank.')
        serial = next(e for e in candidates if e['job']['stages'] == [[fixed_word]])
        control = next(e for e in lock['jobs'] if e['job']['task'] == task and e['job']['scope'] == 'control')
        roles = lock['selected_by_task'][task]
        if roles['serial_baseline_job_id'] != serial['job_id'] or roles['residual_control_job_id'] != control['job_id']:
            raise RuntimeError('Locked controls are inconsistent.')
        subgroup = [e for e in candidates if e['job']['has_path_revisit'] and not e['job']['duplicate_branch']]
        if lock['secondary_revisit_candidates'][task]['selected_job_id'] != subgroup[0]['job_id']:
            raise RuntimeError('Locked secondary selection differs from Validation rank.')
    lock['_lock_path'], lock['_lock_sha256'] = str(path), actual_hash
    lock['_recorded_paths'] = {
        key: lock[key] for key in ('runs_dir', 'jobs_path', 'protocol_lock_path')}
    lock['runs_dir'] = str(Path(runs_dir).resolve())
    lock['jobs_path'] = str(Path(jobs_path).resolve())
    lock['protocol_lock_path'] = str(Path(protocol_path).resolve())
    return lock


def wilson_interval(correct, n, z=1.959963984540054):
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError('Wilson interval requires 0 <= correct <= n and n > 0.')
    proportion = correct/n
    denominator = 1.0+z*z/n
    center = (proportion+z*z/(2*n))/denominator
    radius = z*math.sqrt(proportion*(1-proportion)/n+z*z/(4*n*n))/denominator
    return [max(0.0, center-radius), min(1.0, center+radius)]


def _add_intervals(metrics, arrays):
    metrics['accuracy_ci95_wilson'] = wilson_interval(metrics['correct'], metrics['n'])
    metrics['ci_scope'] = 'Finite Test samples conditional on one trained model; not a seed CI.'
    for count, group in metrics['by_count'].items():
        mask = arrays['count'] == int(count)
        group['correct'] = int((arrays['prediction'][mask] == arrays['target'][mask]).sum())
        group['accuracy_ci95_wilson'] = wilson_interval(group['correct'], group['n'])


def _save_arrays_once(path, arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    _write_once(path, buffer.getvalue())


def _existing_test_result(entry, lock):
    run = Path(entry['run_dir'])
    result_path, predictions_path = run/'test_result.json', run/'test_predictions.npz'
    if not result_path.exists():
        if predictions_path.exists():
            raise RuntimeError(f'Orphan Test archive requires explicit recovery: {entry["job_id"]}')
        return None
    existing = _read_json(result_path)
    if (existing.get('schema') != TEST_SCHEMA or existing.get('job_id') != entry['job_id']
            or existing.get('selection_lock_sha256') != lock['_lock_sha256']
            or existing.get('checkpoint_sha256') != entry['checkpoint_sha256']
            or existing.get('training_result_sha256') != entry['result_sha256']
            or existing.get('test_spec') != lock['test_spec']
            or existing.get('evaluation_source_sha256') != tr.sha_file(__file__)):
        raise RuntimeError(f'Existing Test result has different lock/source: {entry["job_id"]}')
    if not predictions_path.exists() or tr.sha_file(predictions_path) != existing['predictions_sha256']:
        raise RuntimeError(f'Test archive missing or changed: {entry["job_id"]}')
    return existing


def _summary_rows(lock, results):
    by_id, rows = {result['job_id']: result for result in results}, []
    for entry in lock['jobs']:
        job, test = entry['job'], by_id[entry['job_id']]
        roles = lock['selected_by_task'][job['task']]
        row = {
            'job_id': job['job_id'], 'route_id': job['id'], 'task': job['task'], 'scope': job['scope'],
            'seed': job['seed'], 'physical_blocks': job['physical_blocks'], 'parameters': entry['parameters'],
            'completed_updates': tr.PROTOCOL['steps'], 'block_calls': job['block_calls'],
            'stage_count': job['stage_count'], 'max_serial_depth': job['max_serial_depth'],
            'min_serial_depth': job['min_serial_depth'], 'max_parallel_branches': job['max_parallel_branches'],
            'parallel_stages': job['parallel_stages'], 'has_path_revisit': job['has_path_revisit'],
            'duplicate_branch': job['duplicate_branch'], 'residual_control': job['residual_control'],
            'stages': json.dumps(job['stages'], separators=(',', ':')), 'validation_rank': entry['validation_rank'],
            'selected_primary': entry['is_primary_candidate'],
            'selected_secondary_revisit': entry['is_secondary_revisit_candidate'],
            'is_fixed_serial_baseline': job['job_id'] == roles['serial_baseline_job_id'],
            'training_seconds': entry['training_seconds'], 'test_evaluation_seconds': test['evaluation_seconds'],
            'train_probe_n': entry['train_probe_in_sample']['n'],
            'train_probe_accuracy': entry['train_probe_in_sample']['accuracy'],
            'train_probe_loss': entry['train_probe_in_sample']['loss'],
            'validation_n': entry['validation']['n'], 'validation_accuracy': entry['validation']['accuracy'],
            'validation_loss': entry['validation']['loss'],
            'test_id_n': test['id']['n'], 'test_id_accuracy': test['id']['accuracy'],
            'test_id_loss': test['id']['loss'], 'test_id_ci95_low': test['id']['accuracy_ci95_wilson'][0],
            'test_id_ci95_high': test['id']['accuracy_ci95_wilson'][1],
            'test_ood_n': '', 'test_ood_accuracy': '', 'test_ood_loss': '',
            'test_ood_ci95_low': '', 'test_ood_ci95_high': '',
            'id_by_count': json.dumps(test['id']['by_count'], separators=(',', ':')),
            'ood_by_count': '', 'selection_lock_sha256': lock['_lock_sha256'],
        }
        if test.get('ood') is not None:
            row.update(test_ood_n=test['ood']['n'], test_ood_accuracy=test['ood']['accuracy'],
                       test_ood_loss=test['ood']['loss'], test_ood_ci95_low=test['ood']['accuracy_ci95_wilson'][0],
                       test_ood_ci95_high=test['ood']['accuracy_ci95_wilson'][1],
                       ood_by_count=json.dumps(test['ood']['by_count'], separators=(',', ':')))
        rows.append(row)
    # Preserve Validation rank, never sort the report using Test performance.
    return sorted(rows, key=lambda row: (row['task'], row['scope'] != 'discovery',
                                        row['validation_rank'] or 0, row['job_id']))


def evaluate_locked(blocks, jobs_path=ROOT/'jobs.jsonl', runs_dir=ROOT/'runs',
                    protocol_path=ROOT/'protocol_lock.json'):
    _configure_torch()
    lock = load_verified_lock(blocks, jobs_path, runs_dir, protocol_path)
    specification = lock['test_spec']
    started_path = ROOT/f'test_started_n{blocks}.json'
    if started_path.exists():
        if _read_json(started_path)['selection_lock_sha256'] != lock['_lock_sha256']:
            raise RuntimeError('Existing Test-start record belongs to a different selection lock.')
    else:
        _write_once(started_path, _json_bytes({
            'started_at_utc': _utc_now(), 'selection_lock_sha256': lock['_lock_sha256'],
            'evaluation_source_sha256': tr.sha_file(__file__), 'test_spec': specification,
            'policy': 'Candidate selection frozen; no reselection after Test.'}))
    test_batches, data_hashes = {}, {}
    # The first Test generation occurs only after complete lock verification.
    for task in tr.PROTOCOL['tasks']:
        representative = next(e['job'] for e in lock['jobs'] if e['job']['task'] == task)
        c = tr.config_for(representative)
        test_id = tr.make_eval(c, specification['id_base_seed'], specification['id_n'])
        test_ood = (tr.make_eval(c, specification['addition_ood_base_seed'],
                                len(specification['addition_ood_counts'])*specification['addition_ood_n_per_count'],
                                counts=specification['addition_ood_counts']) if task == 'addition' else None)
        test_batches[task] = (test_id, test_ood)
        data_hashes[task] = {'id': tr.batch_digest(test_id).hex(),
                             'ood': tr.batch_digest(test_ood).hex() if test_ood is not None else None}
    results = []
    for index, entry in enumerate(lock['jobs'], 1):
        job = entry['job']
        existing = _existing_test_result(entry, lock)
        if existing is not None:
            if existing['test_data_sha256'] != data_hashes[job['task']]:
                raise RuntimeError(f'Test regeneration differs from saved result: {job["job_id"]}')
            results.append(existing)
            print(json.dumps({'status': 'verified_existing_test', 'job_id': job['job_id'],
                              'completed': index, 'total': len(lock['jobs'])}), flush=True)
            continue
        if (tr.sha_file(entry['checkpoint_path']) != entry['checkpoint_sha256']
                or tr.sha_file(entry['result_path']) != entry['result_sha256']):
            raise RuntimeError(f'Training artifact changed during Test evaluation: {job["job_id"]}')
        discovery = _read_json(entry['result_path'])
        model = _load_model_checkpoint(job, entry['checkpoint_path'], discovery)
        id_batch, ood_batch = test_batches[job['task']]
        start = time.perf_counter()
        id_metrics, id_arrays = tr.evaluate(model, id_batch, specification['evaluation_batch_size'], save_arrays=True)
        _add_intervals(id_metrics, id_arrays)
        arrays = {'id_'+key: value for key, value in id_arrays.items()}
        ood_metrics = None
        if ood_batch is not None:
            ood_metrics, ood_arrays = tr.evaluate(model, ood_batch, specification['evaluation_batch_size'], save_arrays=True)
            _add_intervals(ood_metrics, ood_arrays)
            arrays.update({'ood_'+key: value for key, value in ood_arrays.items()})
        seconds = time.perf_counter()-start
        run = Path(entry['run_dir'])
        predictions_path = run/'test_predictions.npz'
        _save_arrays_once(predictions_path, arrays)
        result = {
            'schema': TEST_SCHEMA, 'job_id': job['job_id'], 'task': job['task'], 'evaluated_at_utc': _utc_now(),
            'selection_lock_sha256': lock['_lock_sha256'], 'training_result_sha256': entry['result_sha256'],
            'checkpoint_sha256': entry['checkpoint_sha256'], 'evaluation_source_sha256': tr.sha_file(__file__),
            'test_spec': specification, 'test_data_sha256': data_hashes[job['task']],
            'predictions_sha256': tr.sha_file(predictions_path), 'id': id_metrics, 'ood': ood_metrics,
            'evaluation_seconds': seconds,
            'hardware': {**tr.hardware(), 'evaluation_batch': specification['evaluation_batch_size']},
            'selection_role': {'primary': entry['is_primary_candidate'],
                               'secondary_revisit_exploratory': entry['is_secondary_revisit_candidate'],
                               'validation_rank': entry['validation_rank']},
            'interpretation': 'One discovery seed; numerical Test uncertainty conditional on this trained model. '
                              'Full table is descriptive. No candidate reselection permitted.',
        }
        _write_once(run/'test_result.json', _json_bytes(result))
        results.append(result)
        print(json.dumps({'status': 'test_completed', 'job_id': job['job_id'], 'completed': index,
                          'total': len(lock['jobs']), 'id_accuracy': id_metrics['accuracy'], 'seconds': seconds}), flush=True)
    rows = _summary_rows(lock, results)
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    payload = output.getvalue().encode('utf-8')
    summary_path = ROOT/f'summary_n{blocks}.csv'
    if summary_path.exists():
        if summary_path.read_bytes() != payload:
            raise RuntimeError('Existing summary differs; refuse to replace it.')
    else:
        _write_once(summary_path, payload)
    return {'status': 'all_locked_tests_completed', 'blocks': blocks, 'jobs_evaluated': len(results),
            'discovery_jobs': lock['discovery_job_count'], 'controls': lock['control_job_count'],
            'summary_path': str(summary_path), 'summary_sha256': tr.sha_file(summary_path),
            'selection_lock_sha256': lock['_lock_sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks', type=int, choices=sorted(EXPECTED_ROUTES), required=True)
    parser.add_argument('--mode', choices=['lock', 'verify', 'evaluate'], required=True)
    parser.add_argument('--jobs', type=Path, default=ROOT/'jobs.jsonl')
    parser.add_argument('--runs', '--output', dest='runs', type=Path, default=ROOT/'runs')
    parser.add_argument('--protocol-lock', type=Path, default=ROOT/'protocol_lock.json')
    args = parser.parse_args()
    try:
        if args.mode == 'lock':
            result = create_lock(args.blocks, args.jobs, args.runs, args.protocol_lock)
        elif args.mode == 'evaluate':
            result = evaluate_locked(args.blocks, args.jobs, args.runs, args.protocol_lock)
        else:
            lock = load_verified_lock(args.blocks, args.jobs, args.runs, args.protocol_lock)
            result = {'status': 'verified_no_test_generation', 'path': lock['_lock_path'],
                      'sha256': lock['_lock_sha256'], 'jobs': len(lock['jobs'])}
    except (RuntimeError, ValueError, KeyError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
