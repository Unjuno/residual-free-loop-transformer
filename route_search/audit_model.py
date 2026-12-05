"""Necessary conformance checks for the residual-free route study.

No optimizer updates or benchmark outcome selection occur here. Output records
the environment and numerical errors rather than making performance claims.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "base"))
import experiment as base
from addition_run import sample_addition
from route_model import RouteModel


def maximum_error(a, b):
    return float((a - b).abs().max())


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = 921053
    c = base.Config(variant="B", layers=2, loops=2, task="memory", seed=seed)
    b = base.sample(np.random.default_rng(730196), 12, c)
    records = {"kind": "implementation_conformance_no_training", "torch": torch.__version__,
               "dtype": "float32", "device": "cpu", "threads": 1, "seed": seed}

    # Frozen serial model equivalence, including gradients and initialization.
    torch.manual_seed(seed)
    old = base.Model(c)
    torch.manual_seed(seed)
    route = RouteModel(c, [["ABAB"]])
    assert list(old.state_dict()) == list(route.state_dict())
    assert all(torch.equal(old.state_dict()[k], route.state_dict()[k]) for k in old.state_dict())
    old_logits, new_logits = old(b), route(b)
    assert torch.equal(old_logits, new_logits)
    F.cross_entropy(old_logits, b["target"]).backward()
    F.cross_entropy(new_logits, b["target"]).backward()
    grad_error = max(maximum_error(p.grad, q.grad) for p, q in zip(old.parameters(), route.parameters()))
    assert grad_error == 0.0
    records["frozen_B_serial"] = {"initial_parameters_exact": True, "logits_exact": True,
                                  "maximum_gradient_difference": grad_error,
                                  "parameters": sum(p.numel() for p in route.parameters())}

    # Residual control reproduces A with no external/loop shortcut.
    ca = dataclasses.replace(c, variant="A")
    torch.manual_seed(seed)
    oa = base.Model(ca)
    torch.manual_seed(seed)
    ra = RouteModel(ca, [["ABAB"]], residual=True)
    assert torch.equal(oa(b), ra(b))
    records["frozen_A_serial_control_exact"] = True

    # Route shapes cannot alter initial weights in paired n/seed comparisons.
    torch.manual_seed(seed)
    fork = RouteModel(c, [["A", "B"], ["A", "B"]])
    assert all(torch.equal(route.state_dict()[k], fork.state_dict()[k]) for k in route.state_dict())
    counts = Counter()
    hooks = [block.register_forward_hook(lambda module, args, output, i=i: counts.update([i]))
             for i, block in enumerate(fork.blocks)]
    fork_logits, states = fork(b, trace=True)
    for hook in hooks:
        hook.remove()
    assert counts == Counter({0: 2, 1: 2})
    assert len(states) == 3
    assert all(state.shape == (12, 17, 64) for state in states)
    records["paired_init_exact_across_routes"] = True
    records["branch_call_counts"] = dict(counts)
    records["states_shapes"] = [list(state.shape) for state in states]

    # Independent unrolled copies prove that each occurrence contributes to the
    # same shared block gradient. The reference uses frozen base blocks, rather
    # than the route executor's branching implementation.
    ref = copy.deepcopy(old)
    ref.zero_grad(set_to_none=True)
    copies = [copy.deepcopy(ref.blocks[i]) for i in (0, 1, 0, 1)]
    for block in copies:
        block.zero_grad(set_to_none=True)
    h0 = ref.encode(b)
    h1 = (copies[0](h0, ref.mask) + copies[1](h0, ref.mask)) / 2
    h2 = (copies[2](h1, ref.mask) + copies[3](h1, ref.mask)) / 2
    reference_logits = ref.readout(h2)
    assert torch.equal(reference_logits, fork_logits)
    fork.zero_grad(set_to_none=True)
    F.cross_entropy(fork_logits, b["target"]).backward()
    F.cross_entropy(reference_logits, b["target"]).backward()
    maximum_shared_grad_error = 0.0
    for index in (0, 1):
        occ0, occ1 = dict(copies[index].named_parameters()), dict(copies[index + 2].named_parameters())
        for name, param in fork.blocks[index].named_parameters():
            expected = occ0[name].grad + occ1[name].grad
            error = maximum_error(param.grad, expected)
            maximum_shared_grad_error = max(maximum_shared_grad_error, error)
            assert torch.allclose(param.grad, expected, atol=1e-7, rtol=1e-5), (index, name, error)
    records["mean_merge_reference_exact"] = True
    records["shared_gradient_sum_maximum_difference"] = maximum_shared_grad_error

    # Structural no-bypass check: if every learned linear map is zeroed then
    # every transformed state and its input VJP are zero. No untransformed
    # branch or sublayer/loop skip survives.
    zero = copy.deepcopy(fork)
    with torch.no_grad():
        for block in zero.blocks:
            for module in block.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.zero_()
    x = torch.randn(2, 17, 64, requires_grad=True)
    output = zero.forward_from_state(x)
    dx = torch.autograd.grad(output.sum(), x)[0]
    assert torch.count_nonzero(output) == 0
    assert torch.count_nonzero(dx) == 0
    assert not any(block.residual for block in fork.blocks)
    records["zero_learned_maps_output_and_input_gradient_zero"] = True

    rejected = 0
    for invalid in ([], [[]], [[""]], [["C"]], [["a"]]):
        try:
            RouteModel(c, invalid)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("Invalid/identity route accepted")
    try:
        RouteModel(dataclasses.replace(c, injection=0.1), [["ABAB"]])
    except ValueError:
        rejected += 1
    else:
        raise AssertionError("Forbidden input reinjection accepted")
    records["invalid_or_bypass_specifications_rejected"] = rejected

    # Tasks have visible-input oracles; labels and metadata never enter encode.
    with torch.no_grad():
        labels = (b["dst"] * (b["src"] == b["start"][:, None])).sum(1)
        assert torch.equal(labels, b["target"])
        original = fork(b)
        metadata = {k: v.clone() for k, v in b.items()}
        metadata["target"].zero_()
        metadata["p"].zero_()
        metadata["hops"].zero_()
        assert torch.equal(fork(metadata), original)
        permuted = {k: v.clone() for k, v in b.items()}
        permuted["src"] = b["src"].flip(1)
        permuted["dst"] = b["dst"].flip(1)
        perm_error = maximum_error(fork(permuted), original)
        assert torch.allclose(fork(permuted), original, atol=1e-5, rtol=1e-5)
        addition_checks = []
        for count in range(1, 8):
            ac = dataclasses.replace(c, task="addition")
            ab = sample_addition(np.random.default_rng(1191 + count), 64, ac, hop=count)
            assert torch.equal(ab["dst"].sum(1) % 4, ab["target"])
            assert torch.equal(ab["active"].sum(1), torch.full((64,), count))
            addition_checks.append(count)
    records["memory_visible_input_oracle"] = True
    records["label_metadata_mutation_invariant"] = True
    records["row_permutation_maximum_logit_difference"] = perm_error
    records["addition_visible_input_oracle_counts"] = addition_checks
    assert bool(fork.mask[:-1, :-1].all()) and not bool(fork.mask[:-1, -1].any())
    assert bool(fork.mask[-1].all())
    records["prefix_mask_verified"] = True
    records["source_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("route_model.py", "audit_model.py", "base/experiment.py", "base/addition_run.py")
    }
    records["status"] = "PASS"
    dest = ROOT / "model_audit.json"
    dest.write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
