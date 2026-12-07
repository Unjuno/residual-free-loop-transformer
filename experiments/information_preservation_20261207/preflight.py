"""Independent finite preflight for train-only information preservation.

Two optimizer steps total: one original native model and one new native model,
each updated once on the same batch. No discovery/confirmation training or Test.
"""
import hashlib
import io
import json
import os
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import info
import pilot


MODEL_SEED = 2026121498
DATA_SEED = 2026121497
PERM_SEED = 2026121496
FP64_ATOL = 1e-10
FP64_RTOL = 1e-9


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def tensor_digest(tensor):
    return sha_bytes(tensor.detach().contiguous().numpy().tobytes())


@contextmanager
def forbid_aux_forward(model):
    def reject(*args):
        raise AssertionError('Auxiliary head was called in main-only execution')
    handles = [head.register_forward_pre_hook(reject) for head in model.aux_heads]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def main():
    os.chdir(Path(__file__).resolve().parent)
    output = Path('preflight.json')
    if output.exists():
        raise FileExistsError(output)
    pilot.worker()
    counts = dict(optimizer_step_calls=0, backward_calls=0, autograd_grad_calls=0,
                  full_training_runs=0, test_examples_generated=0)
    checks = []
    detail = {}

    def checked(name, condition, **evidence):
        if not bool(condition):
            raise AssertionError(name)
        checks.append(dict(name=name, passed=True, **evidence))

    def backward(loss):
        counts['backward_calls'] += 1
        loss.backward()

    def gradients(loss, parameters, **kwargs):
        counts['autograd_grad_calls'] += 1
        result = torch.autograd.grad(loss, parameters, allow_unused=True, **kwargs)
        return tuple(torch.zeros_like(p) if g is None else g for p, g in zip(parameters, result))

    result = dict(status='running', timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  source_hashes=info.sources(), preflight_source_sha256=info.sha(__file__),
                  environment=info.environment(), counts=counts, checks=checks, detail=detail,
                  seeds=dict(model=MODEL_SEED, data=DATA_SEED, permutation=PERM_SEED),
                  test_data_read_or_generated=False, training_results_read=False)
    try:
        batches = {task: pilot.sample(np.random.default_rng(DATA_SEED), pilot.BATCH, task)
                   for task in info.TASKS}
        permutation = torch.from_numpy(np.random.default_rng(PERM_SEED).permutation(pilot.BATCH))
        models, initial_main, initial_all, initial_aux = {}, {}, {}, {}
        expected_torch_rng = None
        references = {}
        for residual in (False, True):
            torch.manual_seed(MODEL_SEED)
            reference = pilot.Model('A', residual, 'native')
            references[residual] = reference
            if expected_torch_rng is None:
                expected_torch_rng = torch.get_rng_state().clone()
        expected_main = pilot.digest(references[False].parameters())
        for method in info.METHODS:
            torch.manual_seed(MODEL_SEED)
            model = info.Model(method, MODEL_SEED)
            models[method] = model
            initial_main[method] = pilot.digest(model.main_parameters())
            initial_all[method] = pilot.digest(model.parameters())
            initial_aux[method] = pilot.digest(model.aux_heads.parameters())
            checked(f'{method}: auxiliary initialization preserves main parameters',
                    initial_main[method] == expected_main)
            checked(f'{method}: auxiliary initialization preserves external Torch RNG',
                    torch.equal(torch.get_rng_state(), expected_torch_rng))
            checked(f'{method}: same main/all parameter counts',
                    sum(p.numel() for p in model.main_parameters()) == 51424 and
                    sum(p.numel() for p in model.parameters()) == 56288 and
                    sum(p.numel() for p in model.aux_heads.parameters()) == 4864)
            for task, batch in batches.items():
                with torch.no_grad(), forbid_aux_forward(model):
                    z = model(batch)
                    reference_z = references[method == 'residual'](batch)
                checked(f'{method}/{task}: main inference matches original bitwise',
                        torch.equal(z, reference_z))
            model.zero_grad(set_to_none=True)
            if info.LAMBDAS[method] == 0.:
                with forbid_aux_forward(model):
                    total, z, task, aux = model.objective(batches['memory'], permutation)
                checked(f'{method}: lambda-zero objective equals task and aux is zero',
                        torch.equal(total, task) and aux.item() == 0.)
                backward(total)
                checked(f'{method}: lambda-zero leaves every auxiliary gradient None',
                        all(p.grad is None for p in model.aux_heads.parameters()))
                model.zero_grad(set_to_none=True)
        checked('all eight arms have identical initial main/all/aux tensors',
                len(set(initial_main.values())) == len(set(initial_all.values())) == len(set(initial_aux.values())) == 1)
        detail['initial_hashes'] = dict(main=initial_main, all=initial_all, auxiliary=initial_aux,
                                        external_torch_rng=tensor_digest(expected_torch_rng))

        # Match the actual first training step, including warmup and clipping.
        original, native = references[False], models['native']
        original.zero_grad(set_to_none=True)
        native.zero_grad(set_to_none=True)
        batch = batches['memory']
        backward(F.cross_entropy(original(batch), batch[-1]))
        backward(native.objective(batch, permutation)[0])
        original_parameters = tuple(original.parameters())
        native_parameters = tuple(native.main_parameters())
        checked('native main parameter gradients exactly equal original autograd',
                all(torch.equal(a.grad, b.grad) for a, b in zip(original_parameters, native_parameters)))
        gradient_digest = pilot.digest(p.grad for p in native_parameters)
        original_norm = torch.nn.utils.clip_grad_norm_(original_parameters, 1.)
        native_norm = torch.nn.utils.clip_grad_norm_(native.parameters(), 1.)
        checked('native clipping norm and clipped main gradients match',
                torch.equal(original_norm, native_norm) and
                all(torch.equal(a.grad, b.grad) for a, b in zip(original_parameters, native_parameters)))
        auxiliary_before = pilot.digest(native.aux_heads.parameters())
        old_optimizer = torch.optim.AdamW(original.parameters(), lr=.001 / 30.,
                                         betas=(.9, .999), eps=1e-8, weight_decay=.01,
                                         foreach=False, fused=False)
        new_optimizer = info.optimizer(native)
        new_optimizer.param_groups[0]['lr'] = .001 / 30.
        old_optimizer.step()
        counts['optimizer_step_calls'] += 1
        new_optimizer.step()
        counts['optimizer_step_calls'] += 1
        checked('one matched native AdamW step gives identical main weights',
                pilot.digest(original.parameters()) == pilot.digest(native.main_parameters()))
        checked('lambda-zero auxiliary weights and optimizer state stay unchanged',
                auxiliary_before == pilot.digest(native.aux_heads.parameters()) and
                all(p not in new_optimizer.state for p in native.aux_heads.parameters()))
        for left, right in zip(original_parameters, native_parameters):
            a, b = old_optimizer.state[left], new_optimizer.state[right]
            checked('paired native AdamW parameter state matches',
                    set(a) == set(b) and all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k])
                                             else a[k] == b[k] for k in a))
        detail['native_gradient_and_step'] = dict(raw_gradient_digest=gradient_digest,
                                                  unclipped_gradient_norm=float(original_norm),
                                                  updated_main_digest=pilot.digest(native.main_parameters()),
                                                  learning_rate=.001 / 30.)

        # FP64 linearity across every parameter, including all auxiliary heads.
        gradient_rows = []
        for method in info.METHODS:
            if info.LAMBDAS[method] == 0.:
                continue
            torch.manual_seed(MODEL_SEED)
            model = info.Model(method, MODEL_SEED).double()
            parameters = tuple(model.parameters())
            for task_name, batch in batches.items():
                double_batch = tuple(t.double() if t.is_floating_point() else t for t in batch)
                total, z, main_loss, aux_loss = model.objective(double_batch, permutation)
                with forbid_aux_forward(model):
                    reference_z = model(double_batch)
                checked(f'{method}/{task_name}: objective keeps exact FP64 main logits',
                        torch.equal(z, reference_z))
                checked(f'{method}/{task_name}: scalar objective is declared weighted sum',
                        torch.equal(total, main_loss + info.LAMBDAS[method] * aux_loss))
                total_grad = gradients(total, parameters, retain_graph=True)
                task_grad = gradients(main_loss, parameters, retain_graph=True)
                aux_grad = gradients(aux_loss, parameters)
                expected = tuple(a + info.LAMBDAS[method] * b for a, b in zip(task_grad, aux_grad))
                max_abs = max(float((a-b).abs().max()) for a, b in zip(total_grad, expected))
                error_norm = torch.cat([(a-b).flatten() for a, b in zip(total_grad, expected)]).norm()
                expected_norm = torch.cat([g.flatten() for g in expected]).norm()
                relative_l2 = float(error_norm / expected_norm.clamp_min(1e-30))
                checked(f'{method}/{task_name}: FP64 total gradient decomposes exactly within tolerance',
                        all(torch.allclose(a, b, atol=FP64_ATOL, rtol=FP64_RTOL)
                            for a, b in zip(total_grad, expected)))
                gradient_rows.append(dict(method=method, task=task_name, max_absolute_error=max_abs,
                                           relative_l2_error=relative_l2, atol=FP64_ATOL,
                                           rtol=FP64_RTOL, dtype='float64'))
        detail['gradient_linearity'] = gradient_rows

        # Observe the targets actually passed to the auxiliary criteria.
        original_ce, original_bce = F.cross_entropy, F.binary_cross_entropy_with_logits
        for method in ('shuffle003', 'shuffle010', 'shuffle100'):
            for task_name, batch in batches.items():
                ce_targets, bce_targets = [], []
                def ce_spy(inputs, targets, *args, **kwargs):
                    ce_targets.append(targets.detach().clone())
                    return original_ce(inputs, targets, *args, **kwargs)
                def bce_spy(inputs, targets, *args, **kwargs):
                    bce_targets.append(targets.detach().clone())
                    return original_bce(inputs, targets, *args, **kwargs)
                with torch.no_grad(), patch.object(F, 'cross_entropy', side_effect=ce_spy), \
                        patch.object(F, 'binary_cross_entropy_with_logits', side_effect=bce_spy):
                    models[method].objective(batch, permutation)
                expected_start, expected_bits = batch[2][permutation], batch[3][permutation]
                checked(f'{method}/{task_name}: actual auxiliary targets use the shared batch permutation',
                        len(ce_targets) == 9 and len(bce_targets) == 8 and
                        torch.equal(ce_targets[0], batch[-1]) and
                        all(torch.equal(t, expected_start) for t in ce_targets[1:]) and
                        all(torch.equal(t, expected_bits) for t in bce_targets))
                before = sorted((int(s), tuple(b.tolist())) for s, b in zip(batch[2], batch[3]))
                after = sorted((int(s), tuple(b.tolist())) for s, b in zip(expected_start, expected_bits))
                checked(f'{method}/{task_name}: shuffled joint label multiset is unchanged', before == after)
        rng_rows = []
        for task in info.TASKS:
            control_rng = np.random.default_rng(700000 + MODEL_SEED)
            data_rng = np.random.default_rng(700000 + MODEL_SEED)
            auxiliary_rng = np.random.default_rng(800000 + MODEL_SEED)
            for step in range(3):
                control_batch = pilot.sample(control_rng, pilot.BATCH, task)
                actual_batch = pilot.sample(data_rng, pilot.BATCH, task)
                state_before = json.dumps(data_rng.bit_generator.state, sort_keys=True)
                perm = auxiliary_rng.permutation(pilot.BATCH)
                state_after = json.dumps(data_rng.bit_generator.state, sort_keys=True)
                checked(f'{task}/{step}: auxiliary permutation cannot advance training-data RNG',
                        state_before == state_after and pilot.digest(control_batch) == pilot.digest(actual_batch))
                rng_rows.append(dict(task=task, step=step, batch_digest=pilot.digest(actual_batch),
                                     permutation_sha256=sha_bytes(perm.tobytes())))
        detail['independent_rng'] = rng_rows

        # Loading uses the default constructor seed=0, as evaluation does.
        reload_rows = []
        for method, model in models.items():
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            payload = buffer.getvalue()
            torch.manual_seed(MODEL_SEED + 123)
            restored = info.Model(method)  # Intentionally omit seed.
            default_initial_aux = pilot.digest(restored.aux_heads.parameters())
            checked(f'{method}: default-seed auxiliary initialization differs before reload',
                    default_initial_aux != pilot.digest(model.aux_heads.parameters()))
            restored.load_state_dict(torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True), strict=True)
            checked(f'{method}: default-seed checkpoint reload restores all parameter tensors',
                    pilot.digest(restored.parameters()) == pilot.digest(model.parameters()))
            with torch.no_grad(), forbid_aux_forward(restored):
                checked(f'{method}: checkpoint reload restores inference logits',
                        torch.equal(restored(batches['memory']), model(batches['memory'])))
            reload_rows.append(dict(method=method, serialized_bytes=len(payload),
                                    serialized_sha256=sha_bytes(payload),
                                    recovered_parameter_digest=pilot.digest(restored.parameters())))
        detail['checkpoint_roundtrips'] = reload_rows
        checked('preflight performed exactly two optimizer steps', counts['optimizer_step_calls'] == 2)
        result['status'] = 'PASS'
        result['limitations'] = [
            'Finite preflight checks implementation, not learning improvement or convergence.',
            'FP64 validates gradient decomposition; full training remains CPU FP32.',
            'Auxiliary parameters share the global gradient clip with main parameters.',
            'Batch-shuffled targets retain marginal counts, constant fields and permutation fixed points.',
            'No new inference shortcut; auxiliary loss changes the trained objective and gradients exactly.'
        ]
    except Exception:
        result['status'] = 'FAIL'
        result['traceback'] = traceback.format_exc()
        info.write_json(output, result)
        raise
    result['completed_utc'] = datetime.now(timezone.utc).isoformat()
    result['check_count'] = len(checks)
    info.write_json(output, result)
    print(json.dumps(dict(status=result['status'], check_count=len(checks), counts=counts,
                          source_hashes=result['source_hashes'],
                          preflight_source_sha256=result['preflight_source_sha256'],
                          max_fp64_absolute_gradient_error=max(row['max_absolute_error'] for row in detail['gradient_linearity']),
                          max_fp64_relative_gradient_error=max(row['relative_l2_error'] for row in detail['gradient_linearity'])),
                     indent=2), flush=True)


if __name__ == '__main__':
    main()
