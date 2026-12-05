#!/usr/bin/env python3
"""Post-lock exploratory mechanisms; no test data and no learning updates.

This script measures the actual gradient of mean cross-entropy. It does not use
an arbitrary hidden-state VJP seed and does not multiply the training loss.
The diagnostic set is newly generated with its own fixed seed. Small gradients
may reflect a small loss as well as weak signal transmission; they do not alone
identify a mechanism. Branch removals also change mixture scale and routing.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_routes import (ROOT, batch_digest, config_for, hardware, json_save,
                          make_eval, params_hash, sha_file, source_hashes)
from route_model import RouteModel

DIAGNOSTIC_SEED = 2026120507
DIAGNOSTIC_N = 64
DIAGNOSTIC_MICROBATCH = 16


def phase(name, **detail):
    """Bounded progress instrumentation; no changes to numerical operations."""
    print(json.dumps({"diagnostic_phase": name, "monotonic_seconds": time.monotonic(),
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      **detail}), flush=True)


def l2(tensor):
    # Double precision accumulation avoids losing tiny but representable FP32
    # gradients when the squares would underflow in FP32.
    return float(torch.linalg.vector_norm(tensor.detach().to(torch.float64)))


def distribution(values):
    values = torch.as_tensor(values, dtype=torch.float64).flatten().cpu()
    values = values[torch.isfinite(values)]
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    return {"n": len(values), "mean": float(values.mean()),
            "median": float(torch.quantile(values, 0.5)),
            "minimum": float(values.min()), "maximum": float(values.max())}


def prediction_metrics(logits, batch):
    pred = logits.detach().argmax(-1)
    target = batch["target"]
    loss = F.cross_entropy(logits.detach(), target, reduction="none")
    by_count = {}
    for count in batch["hops"].unique(sorted=True).tolist():
        ix = batch["hops"] == count
        by_count[str(count)] = {"n": int(ix.sum()),
            "accuracy": float((pred[ix] == target[ix]).to(torch.float64).mean()),
            "mean_cross_entropy": float(loss[ix].to(torch.float64).mean())}
    return {"n": len(target), "correct": int((pred == target).sum()),
            "accuracy": float((pred == target).to(torch.float64).mean()),
            "mean_cross_entropy": float(loss.to(torch.float64).mean()),
            "by_count": by_count,
            "predictions": pred.cpu().tolist(), "targets": target.cpu().tolist()}


def state_metrics(state):
    """Token statistics concern graph/value rows; the query row is excluded."""
    x = state.detach().to(torch.float64)
    graph = x[:, :-1]
    centered = graph - graph.mean(dim=1, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    sums = singular.sum(-1, keepdim=True)
    probabilities = singular / sums.clamp_min(torch.finfo(torch.float64).tiny)
    entropy = -(probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(-1)
    erank = torch.where(sums[:, 0] > 0, entropy.exp(), torch.zeros_like(entropy))
    norms = torch.linalg.vector_norm(graph, dim=-1, keepdim=True)
    valid = norms[..., 0] > 0
    unit = graph / norms.clamp_min(torch.finfo(torch.float64).tiny)
    similarities = unit @ unit.transpose(-2, -1)
    pair_valid = valid[:, :, None] & valid[:, None, :]
    identity = torch.eye(graph.shape[1], dtype=torch.bool, device=graph.device)[None]
    pair_valid &= ~identity
    pair_counts = pair_valid.sum((-1, -2))
    per_example_cosine = (similarities * pair_valid).sum((-1, -2)) / pair_counts.clamp_min(1)
    per_example_cosine = per_example_cosine[pair_counts > 0]
    return {
        "shape": list(state.shape),
        "state_rms": float(x.square().mean().sqrt()),
        "query_rms": float(x[:, -1].square().mean().sqrt()),
        "graph_centered_rms": float(centered.square().mean().sqrt()),
        "nonzero_graph_token_fraction": float(valid.to(torch.float64).mean()),
        "graph_offdiagonal_cosine_per_example": distribution(per_example_cosine),
        "graph_centered_effective_rank_per_example": distribution(erank),
        "effective_rank_definition": "exp(entropy(normalized singular values)); zero matrix -> 0",
    }


def actual_loss_gradients(model, batch):
    # Examples do not interact in this architecture (LayerNorm, no BatchNorm,
    # no dropout). Only the example dimension is chunked; every example still
    # traverses its entire route and receives full ordinary backpropagation.
    # CE(sum on chunk)/64 gives every encoded/state gradient the same 1/64
    # scale as a 64-example mean. Parameter gradients sum across all chunks.
    model.zero_grad(set_to_none=True)
    total_n = len(batch["target"])
    logits_parts, state_parts, state_grad_parts = [], [], []
    total_loss_value = 0.0
    for start in range(0, total_n, DIAGNOSTIC_MICROBATCH):
        chunk = {key: value[start:start + DIAGNOSTIC_MICROBATCH] for key, value in batch.items()}
        phase("forward_begin", example_start=start, microbatch_size=len(chunk["target"]))
        chunk_logits, chunk_states = model(chunk, trace=True)
        phase("forward_end", example_start=start, states=len(chunk_states))
        for state in chunk_states:
            state.retain_grad()
        chunk_loss = F.cross_entropy(chunk_logits, chunk["target"], reduction="sum") / total_n
        phase("backward_begin", example_start=start)
        chunk_loss.backward()
        phase("backward_end", example_start=start)
        total_loss_value += float(chunk_loss.detach())
        logits_parts.append(chunk_logits.detach())
        if not state_parts:
            state_parts = [[] for _ in chunk_states]
            state_grad_parts = [[] for _ in chunk_states]
        for index, state in enumerate(chunk_states):
            if state.grad is None:
                raise RuntimeError("A route state has no gradient")
            state_parts[index].append(state.detach())
            state_grad_parts[index].append(state.grad.detach())
        del chunk_logits, chunk_states, chunk_loss, chunk
    logits = torch.cat(logits_parts, dim=0)
    states = [torch.cat(parts, dim=0) for parts in state_parts]
    state_gradients = [torch.cat(parts, dim=0) for parts in state_grad_parts]
    del logits_parts, state_parts, state_grad_parts
    encoded_grad = state_gradients[0]
    all_norm = l2(encoded_grad)
    query_norm = l2(encoded_grad[:, -1])
    blocks = []
    for index, block in enumerate(model.blocks):
        square_sum = 0.0
        missing = []
        nonfinite = []
        for name, parameter in block.named_parameters():
            if parameter.grad is None:
                missing.append(name)
            elif not bool(torch.isfinite(parameter.grad).all()):
                nonfinite.append(name)
            else:
                square_sum += l2(parameter.grad) ** 2
        blocks.append({"block": chr(65 + index),
                       "parameter_gradient_l2": square_sum ** 0.5,
                       "missing_gradient_parameters": missing,
                       "nonfinite_gradient_parameters": nonfinite})
    stage_results = []
    for index, (state, state_gradient) in enumerate(zip(states, state_gradients)):
        phase("state_statistics_begin", stage=index)
        entry = {"stage": index, "state_kind": "encoded_input" if index == 0 else "stage_output",
                 **state_metrics(state)}
        entry["dmean_CE_dstate_l2"] = l2(state_gradient)
        entry["dmean_CE_dquery_l2"] = l2(state_gradient[:, -1])
        stage_results.append(entry)
        phase("state_statistics_end", stage=index)
    result = {
        "gradient_target": "actual mean cross-entropy on the 64-example diagnostic batch",
        "loss_reduction": "mean", "batch_size": len(batch["target"]),
        "example_microbatch_size": DIAGNOSTIC_MICROBATCH,
        "microbatch_objective": "For each chunk: cross_entropy(reduction=sum)/64, then backward; shared parameter gradients accumulate over all four chunks.",
        "arbitrary_unit_terminal_seed_used": False,
        "loss_multiplier": 1.0,
        "mean_cross_entropy": total_loss_value,
        "dmean_CE_dencoded_all_l2": all_norm,
        "dmean_CE_dencoded_graph_rows_l2": l2(encoded_grad[:, :-1]),
        "dmean_CE_dencoded_query_l2": query_norm,
        "encoded_query_to_all_gradient_l2_ratio": query_norm / all_norm if all_norm else None,
        "encoded_query_gradient_per_example_l2": distribution(
            torch.linalg.vector_norm(encoded_grad[:, -1].detach().to(torch.float64), dim=-1)),
        "per_example_gradient_scaling": "These are contributions to a batch mean and include factor 1/64.",
        "physical_block_parameter_gradients": blocks,
        "states": stage_results,
    }
    prediction = prediction_metrics(logits, batch)
    model.zero_grad(set_to_none=True)
    return result, prediction


@torch.no_grad()
def forward_chunks(model, batch, stages_override=None):
    outputs = []
    for start in range(0, len(batch["target"]), DIAGNOSTIC_MICROBATCH):
        chunk = {key: value[start:start + DIAGNOSTIC_MICROBATCH] for key, value in batch.items()}
        if stages_override is None:
            outputs.append(model(chunk).detach())
        else:
            encoded = model.encode(chunk)
            outputs.append(model.readout(model.forward_from_state(encoded, stages_override=stages_override)).detach())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def query_swap(model, batch):
    if model.config.task != "memory":
        return {"applicable": False, "reason": "Addition has constant start=0; graph-query swap is undefined."}
    donor = {name: value.clone() for name, value in batch.items()}
    donor["start"] = (batch["start"] + 1) % model.config.nodes
    # Recompute the donor target from visible source/destination rows, not a
    # previously saved prediction or an internal representation.
    matches = donor["src"] == donor["start"][:, None]
    if not bool((matches.sum(-1) == 1).all()):
        raise RuntimeError("Each query must match exactly one source row")
    donor["target"] = (donor["dst"] * matches).sum(-1)
    clean_logits, donor_logits = forward_chunks(model, batch), forward_chunks(model, donor)
    clean_pred, donor_pred = clean_logits.argmax(-1), donor_logits.argmax(-1)
    differences = (donor_logits - clean_logits).abs().amax(-1)
    clean_correct, donor_correct = clean_pred == batch["target"], donor_pred == donor["target"]
    return {
        "applicable": True,
        "intervention": "Replace query start by (start+1) modulo node_count; graph and hop features unchanged.",
        "n_pairs": len(batch["target"]),
        "target_changed_fraction": float((donor["target"] != batch["target"]).to(torch.float64).mean()),
        "prediction_changed_fraction": float((donor_pred != clean_pred).to(torch.float64).mean()),
        "clean_accuracy": float(clean_correct.to(torch.float64).mean()),
        "donor_accuracy_against_donor_target": float(donor_correct.to(torch.float64).mean()),
        "both_queries_correct_fraction": float((clean_correct & donor_correct).to(torch.float64).mean()),
        "per_pair_maximum_absolute_logit_change": distribution(differences),
        "clean_predictions": clean_pred.tolist(), "donor_predictions": donor_pred.tolist(),
        "clean_targets": batch["target"].tolist(), "donor_targets": donor["target"].tolist(),
        "limitation": "Sensitivity to this 64-pair input change is not a proof of global query dependence or independence.",
    }


@torch.no_grad()
def branch_ablations(model, batch):
    clean_logits = forward_chunks(model, batch)
    clean = prediction_metrics(clean_logits, batch)
    records = []
    for stage_index, stage in enumerate(model.stages):
        if len(stage) < 2:
            continue
        lengths = [len(branch) for branch in stage]
        cases = []
        for branch_index, branch in enumerate(stage):
            replacement = [word for j, word in enumerate(stage) if j != branch_index]
            cases.append(("drop_one_branch_and_remean", branch_index, replacement))
        longest, shortest = max(lengths), min(lengths)
        longest_index = lengths.index(longest)
        shortest_index = lengths.index(shortest)
        cases.append(("keep_one_max_length_branch", longest_index, [stage[longest_index]]))
        if shortest_index != longest_index:
            cases.append(("keep_one_min_length_branch", shortest_index, [stage[shortest_index]]))
        else:
            cases[-1] = ("keep_one_branch_all_lengths_tied", longest_index, [stage[longest_index]])
        for kind, branch_index, replacement in cases:
            phase("branch_intervention_begin", stage=stage_index + 1,
                  intervention=kind, branch_index=branch_index)
            stages = [list(words) for words in model.stages]
            stages[stage_index] = replacement
            logits = forward_chunks(model, batch, stages_override=stages)
            metrics = prediction_metrics(logits, batch)
            records.append({
                "intervention": kind, "stage": stage_index + 1,
                "branch_index_zero_based": branch_index,
                "branch": stage[branch_index], "branch_length": len(stage[branch_index]),
                "original_stage": list(stage), "altered_stage": replacement,
                "all_branch_lengths_equal": longest == shortest,
                "ties_resolved_by": "first branch in the frozen canonical route order",
                "branch_length_tie_count": lengths.count(lengths[branch_index]),
                "metrics": metrics,
                "accuracy_change_percentage_points": 100 * (metrics["accuracy"] - clean["accuracy"]),
                "mean_cross_entropy_change": metrics["mean_cross_entropy"] - clean["mean_cross_entropy"],
                "prediction_changed_fraction": float((logits.argmax(-1) != clean_logits.argmax(-1)).to(torch.float64).mean()),
            })
            phase("branch_intervention_end", stage=stage_index + 1,
                  intervention=kind, branch_index=branch_index)
    return {"applicable": bool(records), "clean": clean, "interventions": records,
            "no_retraining": True,
            "limitation": "Branch deletion changes mixture weights, computation and the state distribution. A drop alone does not isolate semantic information or a sequential algorithm."}


def selected_jobs(lock):
    roles = defaultdict(list)
    for task, selected in lock["selected_by_task"].items():
        for field, role in (("selected_job_id", "primary_validation_winner"),
                            ("serial_baseline_job_id", "fixed_serial_baseline"),
                            ("residual_control_job_id", "residual_positive_control")):
            roles[selected[field]].append({"task": task, "role": role})
    for task, selected in lock.get("secondary_revisit_candidates", {}).items():
        if selected is not None and selected.get("selected_job_id"):
            roles[selected["selected_job_id"]].append({"task": task, "role": "exploratory_revisit_without_duplicate_branch"})
    return roles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--jobs", type=Path, default=ROOT / "jobs.jsonl")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Set thread limits before lock verification or any tensor operations.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    phase("configured", torch_threads=torch.get_num_threads(),
          torch_interop_threads=torch.get_num_interop_threads())
    # This import is deliberately delayed: the independent lock/evaluation
    # implementation is supplied separately. No training-source edits needed.
    from evaluate_locked import load_verified_lock
    phase("selection_lock_verification_begin")
    lock = load_verified_lock(args.blocks, jobs_path=args.jobs, runs_dir=args.runs,
                              protocol_path=ROOT / "protocol_lock.json")
    phase("selection_lock_verification_end")
    output = args.output or ROOT / f"diagnostics_n{args.blocks}.json"
    if output.exists():
        raise RuntimeError("Refuse to overwrite existing diagnostics; choose a new explicit output path")
    diagnostic_source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    partial_dir = output.parent / (output.stem + "_partial")
    partial_dir.mkdir(parents=True, exist_ok=True)
    entries = {entry["job_id"]: entry for entry in lock["jobs"]}
    roles = selected_jobs(lock)
    results = []
    for job_id, job_roles in roles.items():
        phase("job_begin", job_id=job_id)
        entry = entries[job_id]
        job = entry["job"]
        partial_path = partial_dir / (job_id + ".json")
        if partial_path.exists():
            cached = json.loads(partial_path.read_text())
            if (cached["diagnostic_source_sha256"] != diagnostic_source
                    or cached["selection_lock_sha256"] != lock["_lock_sha256"]
                    or cached["diagnostic_seed"] != DIAGNOSTIC_SEED
                    or cached["diagnostic_n"] != DIAGNOSTIC_N
                    or cached["result"]["job"] != job):
                raise RuntimeError("Partial diagnostic source/lock/job does not match")
            results.append(cached["result"])
            phase("verified_partial_job_reused", job_id=job_id)
            continue
        c = config_for(job)
        batch = make_eval(c, DIAGNOSTIC_SEED, DIAGNOSTIC_N)
        checkpoint_path = Path(entry["checkpoint_path"])
        phase("checkpoint_read_begin", job_id=job_id)
        if sha_file(checkpoint_path) != entry["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint no longer matches the selection lock")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        phase("checkpoint_read_end", job_id=job_id)
        if saved["job"] != job or saved["source_sha256"] != source_hashes():
            raise RuntimeError("Checkpoint job/source mismatch")
        measurements = {}
        for state_name in ("initial", "trained"):
            phase("model_state_begin", job_id=job_id, state=state_name)
            torch.manual_seed(job["seed"])
            model = RouteModel(c, job["stages"], residual=job.get("residual_control", False))
            if params_hash(model) != entry["initial_parameter_sha256"]:
                raise RuntimeError("Initial parameters no longer reproduce the frozen run")
            if state_name == "trained":
                model.load_state_dict(saved["model"])
                if params_hash(model) != entry["final_parameter_sha256"]:
                    raise RuntimeError("Final parameters do not match the selected result")
            model.eval()
            phase("actual_loss_gradient_begin", job_id=job_id, state=state_name)
            gradient, predictions = actual_loss_gradients(model, batch)
            phase("actual_loss_gradient_end", job_id=job_id, state=state_name)
            phase("query_swap_begin", job_id=job_id, state=state_name)
            query_swap_result = query_swap(model, batch)
            phase("query_swap_end", job_id=job_id, state=state_name)
            phase("branch_ablations_begin", job_id=job_id, state=state_name)
            branch_result = branch_ablations(model, batch)
            phase("branch_ablations_end", job_id=job_id, state=state_name)
            measurements[state_name] = {
                "parameter_sha256": params_hash(model),
                "prediction_metrics": predictions,
                "actual_loss_gradients": gradient,
                "query_swap": query_swap_result,
                "branch_ablations": branch_result,
            }
            del model
            gc.collect()
            phase("model_state_end", job_id=job_id, state=state_name)
        result = {"job_id": job_id, "roles": job_roles, "job": job,
                  "diagnostic_data_sha256": batch_digest(batch).hex(), "measurements": measurements}
        json_save(partial_path, {"diagnostic_source_sha256": diagnostic_source,
                                "selection_lock_sha256": lock["_lock_sha256"],
                                "diagnostic_seed": DIAGNOSTIC_SEED, "diagnostic_n": DIAGNOSTIC_N,
                                "result": result})
        results.append(result)
        del saved, batch
        gc.collect()
        print(json.dumps({"diagnosed_job_id": job_id, "states": ["initial", "trained"]}), flush=True)
    report = {
        "status": "completed", "analysis_kind": "post_selection_exploratory_mechanism_diagnostics",
        "blocks": args.blocks, "diagnostic_seed": DIAGNOSTIC_SEED, "examples_per_task": DIAGNOSTIC_N,
        "example_microbatch_size": DIAGNOSTIC_MICROBATCH,
        "numerical_implementation": "Chunk only the example dimension into 16. Backpropagate CE(sum)/64 for each chunk, accumulate parameter gradients, concatenate encoded/state gradients at their 1/64 scale, and concatenate detached states before the unchanged 64-example statistics.",
        "numerical_equivalence_caveat": "The objective and full-route BPTT are identical in real arithmetic because this model has no BatchNorm, dropout or cross-example operation. FP32 kernel choices and accumulation order can cause small numerical differences from a single batch of 64; bitwise equivalence is not claimed.",
        "selection_data": "validation only, read from verified selection lock",
        "test_data_used": False, "optimizer_updates": 0,
        "gradient_definition": "d(mean CE over 64 diagnostic examples)/d(encoded state), ordinary backward",
        "uncertainty": "One trained seed and 64 diagnostic examples per task; point estimates are exploratory, with no causal generalization or independent-seed confirmation.",
        "gradient_caveat": "Gradients depend on prediction confidence and loss as well as state transmission. Low trained gradients alone are not evidence of a failed transmission path.",
        "branch_caveat": "Ablations change routing, mixtures and computation; tied maximum/minimum length branches do not provide a depth contrast.",
        "hardware": hardware(), "training_source_sha256": source_hashes(),
        "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selection_lock_sha256": lock["_lock_sha256"],
        "resume_policy": "Reuse only completed per-job diagnostics with matching source/lock/seed/n/job.",
        "jobs": results,
    }
    json_save(output, report)
    print(json.dumps({"output": str(output.resolve()), "jobs_diagnosed": len(results)}), flush=True)


if __name__ == "__main__":
    main()
