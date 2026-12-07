"""Exploratory posthoc input-retention/binding appendix; never used to select.

Prepare before running; main requires all scheduled training to be complete.
Only discovery checkpoints are probed. No optimizer is constructed, no backward
is called, and no confirmatory Test input or result is read or generated.

For 16 fresh fixed memory worlds, vary the query start over every symbol while
holding all memory tokens fixed. The copied no-grad forward captures the query
after embedding and each of the 8 sublayers. Its logits must be bitwise equal
to the model's ordinary no-grad forward for exactly the same batch.

All three information-preservation candidates are probed regardless of their
selection outcome, alongside native/residual. Auxiliary heads are decoded too;
heads in native/residual are explicitly labeled unused/untrained controls.
Between-start variance and decoding are descriptive at the loaded weights.
They do not identify causality, irreversibility, or failure of optimization.
"""
import argparse
import itertools
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import pilot
import info as tr
from torch.nn import functional as F


WORLD_RNG_SEED = 2026121710
WORLD_COUNT = 16
START_COUNT = 16
EXPECTED_SUBLAYERS = 8
PROBE_BATCH_SIZE = START_COUNT
METHODS_TO_PROBE = ('native', 'residual', 'aux003', 'aux010', 'aux100')


def now():
    return datetime.now(timezone.utc).isoformat()


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite descriptive sample')
    return dict(n=int(values.size), mean=float(values.mean()),
                median=float(np.median(values)), minimum=float(values.min()),
                maximum=float(values.max()))


def completion_guard(phase, expected_count, source_hashes, protocol_hash):
    path = Path(phase + '_completion.json')
    if not path.exists():
        raise RuntimeError(f'{phase} training is not complete; do not run this probe yet')
    completion = json.loads(path.read_text())
    if (completion.get('planned') != expected_count or
            completion.get('completed') != expected_count or
            completion.get('failed') != 0):
        raise RuntimeError(f'{phase} has missing or failed planned training; probe blocked')
    if (completion.get('source_hashes') != source_hashes or
            completion.get('protocol_sha256') != protocol_hash):
        raise RuntimeError(f'{phase} completion source/protocol mismatch')
    return dict(path=str(path), sha256=tr.sha(path), content=completion)


def audit_inputs():
    """Read only locks and completed discovery rows; never held-out results."""
    protocol = tr.check_lock()
    source_hashes = tr.sources()
    protocol_hash = tr.sha('protocol.json')
    discovery_count = len(tr.TASKS) * len(tr.SEEDS['discovery']) * len(tr.METHODS)
    completions = {
        'discovery': completion_guard('discovery', discovery_count,
                                      source_hashes, protocol_hash)
    }
    selection_path = Path('selection.json')
    if not selection_path.exists():
        raise RuntimeError('Locked discovery selection must exist before probing')
    selection = json.loads(selection_path.read_text())
    if (selection.get('source_hashes') != source_hashes or
            selection.get('protocol_sha256') != protocol_hash):
        raise RuntimeError('Selection source/protocol mismatch')
    selected = selection.get('selected_method')
    eligible = selection.get('eligible')
    if eligible is True:
        if selected not in tr.CANDIDATES:
            raise RuntimeError('Eligible selection is not a predefined candidate')
        shuffle = 'shuffle' + selected[3:]
        if selection.get('selected_shuffle') != shuffle or shuffle not in tr.METHODS:
            raise RuntimeError('Inconsistent matched-shuffle selection')
        confirmation_methods = ('native', 'residual', selected, shuffle)
        expected = len(tr.TASKS) * len(tr.SEEDS['confirmation']) * len(confirmation_methods)
        completions['confirmation'] = completion_guard('confirmation', expected,
                                                        source_hashes, protocol_hash)
        jobs_path = Path('confirmation_jobs.json')
        jobs = json.loads(jobs_path.read_text())
        if jobs.get('selection_sha256') != tr.sha(selection_path):
            raise RuntimeError('Selection changed after confirmation training was scheduled')
    elif eligible is False and selected == 'native':
        pass
    else:
        raise RuntimeError('Inconsistent discovery selection/fallback')

    methods = METHODS_TO_PROBE
    evidence = []
    for seed, method in itertools.product(tr.SEEDS['discovery'], methods):
        row_path = Path('runs/discovery') / f'memory_{seed}_{method}.json'
        row = json.loads(row_path.read_text())
        if (row.get('phase'), row.get('task'), row.get('seed'), row.get('method')) != (
                'discovery', 'memory', seed, method):
            raise RuntimeError(f'Run identity mismatch: {row_path}')
        if (row.get('steps') != tr.STEPS or
                row.get('optimizer_step_calls') != tr.STEPS or
                row.get('failure') is not None):
            raise RuntimeError(f'Incomplete or failed discovery checkpoint: {row_path}')
        if (row.get('source_hashes') != source_hashes or
                row.get('protocol_sha256') != protocol_hash):
            raise RuntimeError(f'Run source/protocol mismatch: {row_path}')
        checkpoint = Path(row['weight_path'])
        if (checkpoint.parent != Path('weights/discovery') or
                checkpoint.name != f'memory_{seed}_{method}.pt'):
            raise RuntimeError(f'Refuse checkpoint outside the expected discovery path: {checkpoint}')
        if not checkpoint.exists() or tr.sha(checkpoint) != row['weight_sha256']:
            raise RuntimeError(f'Checkpoint hash mismatch: {checkpoint}')
        evidence.append(dict(seed=seed, method=method, row_path=str(row_path),
                             row_sha256=tr.sha(row_path), checkpoint_path=str(checkpoint),
                             checkpoint_sha256=row['weight_sha256'],
                             param_digest=row['param_digest'], training_steps=row['steps']))
    forbidden = {int(value) for phase in tr.SPLITS.values() for value in phase.values()}
    forbidden.update(int(seed) + 700000 for seeds in tr.SEEDS.values() for seed in seeds)
    if WORLD_RNG_SEED in forbidden:
        raise RuntimeError('Probe RNG seed overlaps an existing data-stream seed')
    return protocol, selection, methods, completions, evidence


def counterfactual_worlds():
    """Sample memory tables, then recompute all 16 targets for every table."""
    original = pilot.sample(np.random.default_rng(WORLD_RNG_SEED), WORLD_COUNT, 'memory')
    world_src, world_dst, _, world_bits, _ = original
    src = world_src.numpy().copy()
    dst = world_dst.numpy().copy()
    bits = world_bits.numpy().copy()
    if not (np.array_equal(np.sort(src, axis=1), np.tile(np.arange(16), (WORLD_COUNT, 1))) and
            np.array_equal(np.sort(dst, axis=1), np.tile(np.arange(16), (WORLD_COUNT, 1)))):
        raise RuntimeError('Memory worlds are not permutations of the 16 symbols')
    if not np.array_equal(bits, np.tile(np.array([1., 0., 0.], dtype=np.float32), (WORLD_COUNT, 1))):
        raise RuntimeError('Probe requires one-hop Memory worlds')
    mapping = np.empty((WORLD_COUNT, START_COUNT), dtype=np.int64)
    mapping[np.arange(WORLD_COUNT)[:, None], src] = dst
    starts = np.tile(np.arange(START_COUNT, dtype=np.int64), WORLD_COUNT)
    targets = mapping.reshape(-1).copy()
    batch = tuple(torch.from_numpy(value) for value in (
        np.repeat(src, START_COUNT, axis=0),
        np.repeat(dst, START_COUNT, axis=0),
        starts,
        np.repeat(bits, START_COUNT, axis=0),
        targets,
    ))
    # Target reconstruction is verified from token pairs, not the discarded
    # single original query or any stored evaluation target.
    token_match = batch[0].numpy() == starts[:, None]
    if not np.all(token_match.sum(1) == 1):
        raise RuntimeError('Query key does not occur exactly once in memory')
    direct_targets = (batch[1].numpy() * token_match).sum(1)
    if not np.array_equal(direct_targets, targets):
        raise RuntimeError('All-start target reconstruction failed')
    arrays = dict(world_src=src, world_dst=dst, world_bits=bits,
                  successor_by_start=mapping, query_starts=starts.reshape(WORLD_COUNT, START_COUNT),
                  targets=targets.reshape(WORLD_COUNT, START_COUNT),
                  batch_src=batch[0].numpy(), batch_dst=batch[1].numpy(),
                  batch_start=batch[2].numpy(), batch_bits=batch[3].numpy(),
                  batch_target=batch[4].numpy())
    return batch, arrays


@torch.no_grad()
def copied_forward(model, batch):
    """Exact topology-A forward copy without any custom-autograd wrapper."""
    if model.edges or len(model.ops) != EXPECTED_SUBLAYERS:
        raise RuntimeError('Unexpected architecture; copied forward must be re-audited')
    src, dst, start, bits, _ = batch
    x = torch.cat([
        model.src(src) + model.dst(dst) + model.role.weight[0],
        (model.src(start) + model.hop(bits) + model.role.weight[1])[:, None],
    ], dim=1)
    query_states = [x[:, -1].clone()]
    for op in model.ops:
        y = op(x, model.mask)
        x = x + y if model.method == 'residual' else y
        query_states.append(x[:, -1].clone())
    logits = model.head(model.norm(x[:, -1]))
    return logits, torch.stack(query_states, dim=0)


def variation(values):
    """Values: [..., start, feature]. Reduce starts within each fixed world.

    variance_mean = mean over features of the population variance across starts.
    energy_mean = mean squared value across starts and features.
    Their ratio equals centered vector energy / total vector energy; it is
    dimensionless and lies in [0,1] up to floating-point error. Exact zero-energy
    worlds have ratio 0 by convention and are flagged separately.
    """
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite forward states or logits')
    centered = values - values.mean(axis=-2, keepdims=True)
    variance_mean = np.mean(centered * centered, axis=(-2, -1))
    energy_mean = np.mean(values * values, axis=(-2, -1))
    ratio = np.divide(variance_mean, energy_mean,
                      out=np.zeros_like(variance_mean), where=energy_mean > 0.)
    if not np.all((ratio >= 0.) & (ratio <= 1. + 1e-12)):
        raise FloatingPointError('Normalized within-world variation outside its mathematical bounds')
    return variance_mean, energy_mean, ratio, energy_mean == 0.


def auxiliary_metrics(head_logits, batch):
    """Score the actual eight heads; no fit, optimizer, or new decoder."""
    if head_logits.shape != (EXPECTED_SUBLAYERS, WORLD_COUNT, START_COUNT, 19):
        raise RuntimeError('Unexpected auxiliary logit shape')
    if not np.isfinite(head_logits).all():
        raise FloatingPointError('Nonfinite auxiliary logits')
    starts = batch[2].numpy().reshape(WORLD_COUNT, START_COUNT)
    bits = batch[3].numpy().reshape(WORLD_COUNT, START_COUNT, 3)
    start_targets = np.broadcast_to(starts[None], head_logits.shape[:3]).copy()
    bit_targets = np.broadcast_to(bits[None], head_logits.shape[:3] + (3,)).copy()
    start_predictions = head_logits[..., :16].argmax(-1).astype(np.int16)
    bit_predictions = (head_logits[..., 16:] >= 0.).astype(np.uint8)
    start_correct = start_predictions == start_targets
    bit_correct = bit_predictions == bit_targets
    exact_bits_correct = bit_correct.all(-1)
    decoded = torch.from_numpy(head_logits).double()
    start_ce = F.cross_entropy(decoded[..., :16].reshape(-1, 16),
                               torch.from_numpy(start_targets).reshape(-1).long(),
                               reduction='none').reshape(EXPECTED_SUBLAYERS, WORLD_COUNT, START_COUNT).numpy()
    bit_bce = F.binary_cross_entropy_with_logits(decoded[..., 16:],
                                                 torch.from_numpy(bit_targets).double(),
                                                 reduction='none').numpy()
    start_ce_world = start_ce.mean(axis=-1)
    bit_bce_world = bit_bce.mean(axis=(-2, -1))
    unique_starts = np.array([[len(np.unique(predictions)) for predictions in layer]
                              for layer in start_predictions], dtype=np.int16)
    per_layer = []
    for layer in range(EXPECTED_SUBLAYERS):
        per_layer.append(dict(layer=layer + 1,
                              start_correct=int(start_correct[layer].sum()),
                              start_n=WORLD_COUNT * START_COUNT,
                              start_accuracy_percent=100. * float(start_correct[layer].mean()),
                              start_accuracy_percent_by_world=distribution(100. * start_correct[layer].mean(axis=-1)),
                              start_ce_by_world=distribution(start_ce_world[layer]),
                              start_unique_labels_by_world=distribution(unique_starts[layer]),
                              worlds_start_ce_below_log16=int((start_ce_world[layer] < np.log(16.)).sum()),
                              worlds_start_ce_below_log16_by_1e_minus6=int((start_ce_world[layer] < np.log(16.) - 1e-6).sum()),
                              hop_bit_correct=int(bit_correct[layer].sum()),
                              hop_bit_n=WORLD_COUNT * START_COUNT * 3,
                              hop_bit_accuracy_percent=100. * float(bit_correct[layer].mean()),
                              hop_exact_query_accuracy_percent=100. * float(exact_bits_correct[layer].mean()),
                              hop_bce_by_world=distribution(bit_bce_world[layer])))
    arrays = dict(aux_logits=head_logits, aux_start_predictions=start_predictions,
                  aux_bit_predictions=bit_predictions, aux_start_targets=start_targets,
                  aux_bit_targets=bit_targets.astype(np.uint8), aux_start_correct=start_correct,
                  aux_bit_correct=bit_correct, aux_exact_bits_correct=exact_bits_correct,
                  aux_start_ce=start_ce, aux_bit_bce=bit_bce,
                  aux_start_ce_by_world=start_ce_world, aux_bit_bce_by_world=bit_bce_world,
                  aux_unique_start_labels_by_world=unique_starts)
    return per_layer, arrays


@torch.no_grad()
def probe_checkpoint(evidence, batch, output):
    seed, method = evidence['seed'], evidence['method']
    identity = f'memory_{seed}_{method}'
    checkpoint = Path(evidence['checkpoint_path'])
    if tr.sha(checkpoint) != evidence['checkpoint_sha256']:
        raise RuntimeError(f'Checkpoint changed after probe lock: {checkpoint}')
    torch.manual_seed(0)  # Constructor values are fully replaced by state_dict.
    model = tr.Model(method)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    model.requires_grad_(False)
    before = pilot.digest(model.parameters())
    if before != evidence['param_digest']:
        raise RuntimeError('Loaded checkpoint parameter digest mismatch')

    states, logits, auxiliary_logits = [], [], []
    elapsed_start = time.perf_counter()
    for world in range(WORLD_COUNT):
        first, last = world * START_COUNT, (world + 1) * START_COUNT
        current = tuple(tensor[first:last] for tensor in batch)
        if not (torch.equal(current[0], current[0][:1].expand_as(current[0])) and
                torch.equal(current[1], current[1][:1].expand_as(current[1])) and
                torch.equal(current[3], current[3][:1].expand_as(current[3]))):
            raise RuntimeError('A counterfactual batch changed its fixed memory world')
        z, query_states = copied_forward(model, current)
        reference = model(current)
        if not torch.equal(z, reference):
            raise AssertionError('Copied hook-free forward is not bitwise equal to model forward')
        if z.requires_grad or query_states.requires_grad or reference.requires_grad:
            raise AssertionError('Probe unexpectedly created an autograd graph')
        logits.append(z.cpu().numpy().copy())
        states.append(query_states.cpu().numpy().copy())
        # The captured state is the same post-sublayer query used in training.
        # Extra heads are evaluated only after both main-forward computations.
        if len(model.aux_heads) != EXPECTED_SUBLAYERS:
            raise RuntimeError('Unexpected number of auxiliary heads')
        decoded = torch.stack([head(F.layer_norm(query_states[layer + 1], (32,), eps=1e-5))
                               for layer, head in enumerate(model.aux_heads)], dim=0)
        if decoded.requires_grad:
            raise AssertionError('Auxiliary probe unexpectedly created an autograd graph')
        auxiliary_logits.append(decoded.cpu().numpy().copy())
    seconds = time.perf_counter() - elapsed_start
    query_states = np.stack(states, axis=1)  # [depth9, world16, start16, feature32]
    logits = np.stack(logits, axis=0)        # [world16, start16, class16]
    auxiliary_logits = np.stack(auxiliary_logits, axis=1)  # [layer8, world16, start16, output19]
    auxiliary_summary, auxiliary_arrays = auxiliary_metrics(auxiliary_logits, batch)
    targets = batch[-1].numpy().reshape(WORLD_COUNT, START_COUNT)
    predictions = logits.argmax(axis=-1).astype(np.int16)
    correct_world = np.sum(predictions == targets, axis=1)
    unique_labels = np.array([len(np.unique(row)) for row in predictions], dtype=np.int16)
    state_variance, state_energy, state_ratio, state_zero = variation(query_states)
    logit_variance, logit_energy, logit_ratio, logit_zero = variation(logits)
    logit_max_span = np.ptp(logits.astype(np.float64), axis=1).max(axis=1)
    after = pilot.digest(model.parameters())
    if after != before or any(parameter.grad is not None for parameter in model.parameters()):
        raise AssertionError('Probe changed parameters or created parameter gradients')
    if tr.sha(checkpoint) != evidence['checkpoint_sha256']:
        raise RuntimeError('Checkpoint file changed during probing')

    raw_path = output / 'raw' / (identity + '.npz')
    write_npz(raw_path, query_states=query_states, logits=logits, predictions=predictions,
              targets=targets.astype(np.int16), query_variance_mean=state_variance,
              query_energy_mean=state_energy, query_normalized_variance=state_ratio,
              query_zero_energy=state_zero, logit_variance_mean=logit_variance,
              logit_energy_mean=logit_energy, logit_normalized_variance=logit_ratio,
              logit_zero_energy=logit_zero, logit_max_absolute_span=logit_max_span,
              correct_by_world=correct_world, unique_predicted_labels_by_world=unique_labels,
              **auxiliary_arrays)
    total = WORLD_COUNT * START_COUNT
    per_depth = []
    for depth in range(EXPECTED_SUBLAYERS + 1):
        per_depth.append(dict(depth=depth, stage='embedding' if depth == 0 else f'sublayer_{depth}',
                              mean_feature_variance=distribution(state_variance[depth]),
                              mean_feature_energy=distribution(state_energy[depth]),
                              normalized_variance=distribution(state_ratio[depth]),
                              zero_energy_worlds=int(state_zero[depth].sum())))
    row = dict(**evidence, correct=int(correct_world.sum()), n=total,
               accuracy_percent=100. * float(correct_world.sum()) / total,
               correct_by_world=correct_world.tolist(),
               unique_predicted_labels_by_world=unique_labels.tolist(),
               unique_predicted_labels=distribution(unique_labels),
               query_states_shape=list(query_states.shape), logits_shape=list(logits.shape),
               query_variation_by_depth=per_depth,
               auxiliary_heads_trained=tr.LAMBDAS[method] > 0.,
               auxiliary_head_status='trained input-reconstruction heads' if tr.LAMBDAS[method] > 0.
                                     else 'unused, untrained random heads; descriptive control only',
               lambda_aux=tr.LAMBDAS[method], auxiliary_metrics_by_layer=auxiliary_summary,
               logits_variation=dict(mean_feature_variance=distribution(logit_variance),
                                     mean_feature_energy=distribution(logit_energy),
                                     normalized_variance=distribution(logit_ratio),
                                     max_absolute_span=distribution(logit_max_span),
                                     zero_energy_worlds=int(logit_zero.sum())),
               all_reference_logits_bitwise_equal=True, parameter_digest_before=before,
               parameter_digest_after=after, raw_path=str(raw_path), raw_sha256=tr.sha(raw_path),
               probe_batch_size=PROBE_BATCH_SIZE, copied_forward_calls=WORLD_COUNT,
               reference_forward_calls=WORLD_COUNT, unique_query_examples=total,
               diagnostic_forward_example_passes=2 * total,
               auxiliary_head_forward_calls=WORLD_COUNT * EXPECTED_SUBLAYERS,
               auxiliary_head_example_passes=total * EXPECTED_SUBLAYERS,
               captured_query_states_per_example=EXPECTED_SUBLAYERS + 1,
               optimizer_step_calls=0, backward_calls=0, parameter_gradients_created=False,
               inference_seconds_including_reference_check=seconds,
               timestamp_utc=now(), interpretation='descriptive exploratory posthoc only')
    tr.write_json(output / 'rows' / (identity + '.json'), row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='query_probe',
                        help='New output directory; refuse overwrite. Relative to this script directory.')
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    protocol, selection, methods, completions, evidence = audit_inputs()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    pilot.worker()
    source_hashes = dict(tr.sources(), **{'info_query_probe.py': tr.sha(__file__)})
    environment = tr.environment()
    environment.update(workers=1, threads_per_worker=1, probe_batch_size=PROBE_BATCH_SIZE)
    manifest = dict(study='posthoc_information_retention_and_binding', timestamp_utc=now(),
                    purpose='Separate input-query decoding from main Memory accuracy across fixed worlds',
                    preregistered_confirmatory=False, candidate_selection_use=False,
                    confirmation_decision_use=False, generates_or_reads_confirmatory_test=False,
                    optimizer_step_calls=0, backward_calls=0,
                    rng_seed=WORLD_RNG_SEED, worlds=WORLD_COUNT, starts_per_world=START_COUNT,
                    unique_query_examples=WORLD_COUNT * START_COUNT,
                    memory_worlds_shared_across_all_checkpoints=True,
                    probe_split='fresh synthetic diagnostic, not validation or Test',
                    methods=list(methods), discovery_seeds=list(tr.SEEDS['discovery']),
                    fixed_all_three_candidates_regardless_of_selection=True,
                    auxiliary_head_control_label='native/residual heads were never trained',
                    checkpoint_phase='discovery', checkpoint_lock=evidence,
                    source_hashes=source_hashes, protocol_sha256=tr.sha('protocol.json'),
                    selection_sha256=tr.sha('selection.json'), training_completions=completions,
                    selected_method=selection['selected_method'], selected_eligible=selection['eligible'],
                    environment=environment,
                    metric_definition={
                        'variance': 'For each world and depth, population variance across16 starts for each feature, then mean over32 features.',
                        'energy': 'For each world and depth, mean squared activation over16 starts and32 features.',
                        'ratio': 'variance / energy; equals centered vector energy divided by total vector energy.',
                        'zero_energy': 'Ratio assigned0 by convention, separately flagged; no epsilon added to denominator.',
                        'logits': 'Same variation and energy calculation across16 output classes, plus max across-class start span.',
                        'aggregation': 'Per-world arrays retained; descriptive mean,median,min,max across16 worlds. No inferential CI.',
                        'auxiliary': 'Actual trained/untrained heads, with the same affine-free LayerNorm as training; start-ID accuracy/CE, hop-bit accuracy/BCE, exact3-bit accuracy.',
                        'auxiliary_ce_arithmetic': 'FP32 head logits; diagnostic CE/BCE computed from them in FP64.',
                        'auxiliary_ce_bound': 'For one fixed world with all16 starts, exactly identical queries imply start CE>=log16 for a fixed decoder. This does not imply task-value binding.',
                        'memory_hop_caveat': 'Hop bits are the constant vector[1,0,0] here; high hop accuracy alone is trivial and is not query retention.',
                        'units': 'All activations, logits and their ratios dimensionless; variance/energy use squared activation units.'},
                    limitations=[
                        'Posthoc descriptive probe; never enters candidate selection or confirmatory PASS.',
                        'Between-start variance is not mutual information, rank, causal mediation or evidence of irreversibility.',
                        'Small variations may carry useful information; large variations may be task-irrelevant.',
                        'Accurate start decoding does not establish correct query-value association.',
                        'Native/residual auxiliary heads are untrained; their low accuracy cannot establish absence of recoverable query information.',
                        'Same fixed16 worlds across checkpoints; no independent uncertainty estimate across worlds or tasks.',
                        'Loaded-weight forward behavior does not establish what other weights or longer training could learn.',
                        'Copied forward is validated at these exact batches, shapes, FP32 CPU backend and checkpoints.'
                    ])
    tr.write_json(output / 'manifest.json', manifest)
    rows = []
    try:
        batch, inputs = counterfactual_worlds()
        input_path = output / 'inputs.npz'
        write_npz(input_path, **inputs)
        tr.write_json(output / 'input_lock.json', dict(path=str(input_path), sha256=tr.sha(input_path),
                                                     batch_digest=pilot.digest(batch), rng_seed=WORLD_RNG_SEED,
                                                     shapes=[list(tensor.shape) for tensor in batch],
                                                     dtypes=[str(tensor.dtype) for tensor in batch]))
        for index, item in enumerate(evidence, 1):
            row = probe_checkpoint(item, batch, output)
            rows.append(row)
            print(json.dumps(dict(index=index, total=len(evidence), seed=row['seed'], method=row['method'],
                                  correct=row['correct'], n=row['n'],
                                  unique_predicted_labels=row['unique_predicted_labels'],
                                  final_query_variation=row['query_variation_by_depth'][-1]['normalized_variance'],
                                  aux_start_accuracy_by_layer=[value['start_accuracy_percent'] for value in row['auxiliary_metrics_by_layer']],
                                  auxiliary_heads_trained=row['auxiliary_heads_trained'],
                                  optimizer_step_calls=0)), flush=True)
        tr.write_json(output / 'summary.json', dict(rows=rows, exploratory_only=True,
                                                   model_evaluations=len(rows),
                                                   optimizer_step_calls=0, backward_calls=0))
        tr.write_json(output / 'completion.json', dict(complete=True, timestamp_utc=now(),
                                                      model_evaluations=len(rows),
                                                      optimizer_step_calls=0, backward_calls=0,
                                                      copied_forward_calls=WORLD_COUNT * len(rows),
                                                      reference_forward_calls=WORLD_COUNT * len(rows),
                                                      unique_query_examples=WORLD_COUNT * START_COUNT,
                                                      per_model_query_examples=WORLD_COUNT * START_COUNT,
                                                      diagnostic_forward_example_passes=2 * WORLD_COUNT * START_COUNT * len(rows),
                                                      auxiliary_head_forward_calls=WORLD_COUNT * EXPECTED_SUBLAYERS * len(rows),
                                                      auxiliary_head_example_passes=WORLD_COUNT * START_COUNT * EXPECTED_SUBLAYERS * len(rows),
                                                      all_reference_logits_bitwise_equal=all(r['all_reference_logits_bitwise_equal'] for r in rows),
                                                      manifest_sha256=tr.sha(output / 'manifest.json'),
                                                      input_lock_sha256=tr.sha(output / 'input_lock.json'),
                                                      summary_sha256=tr.sha(output / 'summary.json'),
                                                      source_hashes=source_hashes))
    except Exception:
        tr.write_json(output / 'failure.json', dict(completed_models=len(rows), timestamp_utc=now(),
                                                   optimizer_step_calls=0, backward_calls=0,
                                                   traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
