#!/usr/bin/env python3
"""Exploratory modulo-4 aggregation task on the unchanged model/trainer.

This is parallel-aggregatable bounded addition, not integer carrying or a
sequential-reasoning benchmark. Run with --task addition. A separate manifest
contains the fixed experimental jobs. --sanity runs checks without training.
"""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import experiment

BASE_SAMPLE = experiment.sample
ADDITION_METADATA = {
    'name': 'bounded_modulo4_parallel_aggregation',
    'positions': 16,
    'active_positions': 'uniform k-element subset of sixteen positions, independently of row shuffling',
    'values': 'independent uniform integers 0,1,2,3 on active positions; zero padding otherwise',
    'label': 'sum of active values modulo 4',
    'query': 'start=0 and three binary features encoding k',
    'training_addend_counts': [1, 2, 3, 4],
    'evaluation_addend_counts': [1, 2, 3, 4, 5, 6, 7],
    'actual_label_classes': [0, 1, 2, 3],
    'output_head_classes': 16,
    'label_aware_chance_accuracy': 0.25,
    'uniform_random_16_head_accuracy': 0.0625,
    'interventions': 'disabled: graph-donor transitions have no valid meaning here',
    'prediction_archive_graph_fields': 'graph_h* arrays contain value-by-position tables, not permutations',
    'prediction_archive_input_fields': 'source_h*, visible_values_h*, values_by_position_h*, active_positions_h*, start_h*, count_bits_h*',
    'interpretation': 'Exploratory secondary task; not a replacement for the primary graph endpoint.',
    'limitations': [
        'Aggregation can be parallel; success is not evidence of sequential reasoning.',
        'The output is modulo4, not integer addition with carries.',
        'Held-out counts change the value-density and input-combination distribution.',
        'Held-out counts also have unseen combinations of binary count features.',
        'The sixteen-class output head is retained for parameter matching although only four labels occur.',
    ],
}


def sample_addition(rng, size, config, hop=None):
    if config.nodes != 16 or config.train_hops != 4:
        raise ValueError('The frozen addition design uses nodes=16 and train_hops=4.')
    batch = BASE_SAMPLE(rng, size, config, hop)
    counts = batch['hops'].numpy()
    # Uniform random ranks select k distinct active positions, independently
    # of the row permutation already produced by BASE_SAMPLE.
    ranks = rng.random((size, config.nodes)).argsort(1)
    active = ranks < counts[:, None]
    values = rng.integers(0, 4, size=(size, config.nodes), dtype=np.int64)
    values[~active] = 0
    sources = batch['src'].numpy()
    visible_values = np.take_along_axis(values, sources, axis=1)
    target = values.sum(axis=1) % 4
    batch['dst'] = torch.from_numpy(visible_values).long()
    batch['start'] = torch.zeros(size, dtype=torch.long)
    batch['target'] = torch.from_numpy(target).long()
    # Base evaluator calls this field graph_h*: metadata documents its new meaning.
    batch['p'] = torch.from_numpy(values).long()
    batch['active'] = torch.from_numpy(active)
    return batch


def no_graph_interventions(model, config, n=512):
    return []


def sanity_check():
    torch.set_num_threads(1)
    c = experiment.Config(task='addition', variant='A', seed=7721)
    torch.manual_seed(c.seed)
    model = experiment.Model(c)
    records = []
    for count in range(1, 8):
        b = sample_addition(np.random.default_rng(9100 + count), 128, c, hop=count)
        # Oracle relies only on visible inputs, independent of stored target/p.
        oracle = torch.remainder(b['dst'].sum(1), 4)
        assert torch.equal(oracle, b['target'])
        visible_active = b['active'].gather(1, b['src'])
        assert bool((b['dst'][~visible_active] == 0).all())
        assert bool((b['active'].sum(1) == count).all())
        assert bool(((b['dst'] >= 0) & (b['dst'] < 4)).all())
        assert bool((b['start'] == 0).all())
        expected_bits = ((count >> np.arange(3)) & 1).astype(np.float32)
        assert np.array_equal(b['bits'].numpy(), np.tile(expected_bits, (len(oracle), 1)))
        assert set(b['target'].tolist()) == {0, 1, 2, 3}
        with torch.no_grad():
            baseline = model(b)
            permuted = {k: v.clone() for k, v in b.items()}
            permuted['src'] = permuted['src'].flip(1)
            permuted['dst'] = permuted['dst'].flip(1)
            reordered_logits = model(permuted)
            row_error = float((reordered_logits - baseline).abs().max())
            assert torch.allclose(reordered_logits, baseline, atol=1e-5, rtol=1e-5)
            metadata = {k: v.clone() for k, v in b.items()}
            metadata['target'] = (metadata['target'] + 1) % 4
            metadata['p'].fill_(15)
            metadata['hops'].fill_(0)
            metadata['active'].fill_(False)
            assert torch.equal(model(metadata), baseline)
        records.append({'addends': count, 'n': len(oracle),
                        'visible_input_oracle_matches': True,
                        'all_four_target_classes_present': True,
                        'zero_padding_correct': True,
                        'row_permutation_max_abs_logit_difference': row_error,
                        'label_metadata_mutation_changes_logits': False})
    model.zero_grad(set_to_none=True)
    batch = sample_addition(np.random.default_rng(63319), 32, c)
    loss = F.cross_entropy(model(batch), batch['target'])
    loss.backward()
    finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert finite
    summary = {
        'test_type': 'label/encoding/permutation checks and one backward pass; no training updates',
        'config': dataclasses.asdict(c), 'task_metadata': ADDITION_METADATA,
        'parameters': sum(p.numel() for p in model.parameters()),
        'finite_gradients': finite, 'checks': records,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(__file__).with_name('addition_sanity.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    base_run = experiment.run

    def run_with_metadata(config, output):
        if config.task != 'addition':
            raise ValueError('Use --task addition for this secondary-task wrapper.')
        result = base_run(config, output)
        path = Path(output) / f'{config.stage}_{config.task}_{config.variant}_s{config.seed}'
        # Save the actual arithmetic inputs, using exactly the evaluator's
        # deterministic generation seeds; retain graph_h* as a compatibility
        # alias of values_by_position_h*, not as a graph permutation.
        with np.load(path / 'predictions.npz') as archive:
            arrays = {key: archive[key] for key in archive.files}
        for count in range(1, 8):
            batch = sample_addition(np.random.default_rng(config.eval_seed + count * 104729),
                                    config.eval_n, config, hop=count)
            if not np.array_equal(arrays[f'target_h{count}'], batch['target'].numpy()):
                raise RuntimeError('Saved addition inputs do not match evaluation labels.')
            for name, field in [('source', 'src'), ('visible_values', 'dst'),
                                ('values_by_position', 'p'), ('active_positions', 'active'),
                                ('start', 'start'), ('count_bits', 'bits')]:
                arrays[f'{name}_h{count}'] = batch[field].numpy()
        np.savez_compressed(path / 'predictions.npz', **arrays)
        hashes = {
            'experiment.py': hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest(),
            'addition_run.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        metadata = {'task_metadata': ADDITION_METADATA, 'source_sha256_all': hashes}
        result.update(metadata)
        (path / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        (path / 'addition_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        checkpoint = torch.load(path / 'model.pt', map_location='cpu', weights_only=True)
        checkpoint.update(metadata)
        torch.save(checkpoint, path / 'model.pt')
        print(json.dumps({'addition_metadata_complete': path.name, 'source_sha256_all': hashes}), flush=True)
        return result

    experiment.sample = sample_addition
    experiment.interventions = no_graph_interventions
    experiment.run = run_with_metadata
    experiment.main()


if __name__ == '__main__':
    if sys.argv[1:] == ['--sanity']:
        sanity_check()
    else:
        main()
