"""Independent record, stream, checkpoint and final-metric audit for state_gain.

Run in the experiment directory after all 128 fixed jobs finish. This script
does not retrain models, alter experiment inputs or overwrite existing outputs.
Per-step guard checks use the recorded events; they are not a full weight replay.
"""
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t
from torch.nn.attention import sdpa_kernel, SDPBackend

import pilot
import train_feedback as tf
import state_gain as sg


OUTPUTS = ("audit.json", "summary.json", "counts.tsv")


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(a, b, context, atol=1e-12, rtol=1e-12):
    require(np.allclose(a, b, atol=atol, rtol=rtol), context)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.ndim == 1 and len(a) > 0 and np.isfinite(a).all(), "invalid summary values")
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                minimum=float(a.min()), maximum=float(a.max()), values=a.tolist())


def metric_stats(rows, key):
    metrics = [r["curve"][-1][key] for r in rows]
    if metrics[0] is None:
        require(all(v is None for v in metrics), "mixed absent OOD values")
        return None
    result = stats([100. * v[0] / v[1] for v in metrics])
    result["correct"] = [v[0] for v in metrics]
    result["total"] = [v[1] for v in metrics]
    result["cross_entropy"] = stats([v[2] for v in metrics])
    return result


def paired_contrast(lookup, task, first, second, metric, critical, primary):
    deltas = []
    for seed in sg.EVAL_SEEDS:
        a = lookup[(task, seed, first)]["curve"][-1][metric]
        b = lookup[(task, seed, second)]["curve"][-1][metric]
        require(a[1] == b[1] == 512, "paired denominator mismatch")
        deltas.append(100. * (a[0] - b[0]) / 512.)
    a = np.asarray(deltas)
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    standard_error = sd / math.sqrt(len(a))
    margin = critical * standard_error
    return dict(task=task, first=first, second=second, metric=metric,
                unit="percentage points", primary=primary, n=len(a), seeds=list(sg.EVAL_SEEDS),
                deltas=deltas, mean=mean, median=float(np.median(a)),
                sd=sd, standard_error=standard_error, coverage_factor=critical,
                confidence_level=.9875 if primary else .95,
                ci_lower=mean-margin, ci_upper=mean+margin,
                wins=int((a > 0).sum()), ties=int((a == 0).sum()), losses=int((a < 0).sum()))


def guard_stats(events):
    accepted = [e for e in events if e["accepted"]]
    monitors = [e for e in events if e["monitor_base"] is not None]
    accepted_monitors = [e for e in accepted if e["monitor_base"] is not None]
    result = dict(events=len(events), accepted=len(accepted), rejected=len(events)-len(accepted),
                  accept_fraction=len(accepted)/len(events) if events else None)
    if events:
        result["candidate_train_loss_change"] = stats([e["candidate_loss"]-e["base_loss"] for e in events])
        result["applied_train_loss_change"] = stats([e["actual_loss"]-e["base_loss"] for e in events])
    if monitors:
        result.update(monitor_events=len(monitors),
                      monitor_candidate_improves=sum(e["monitor_candidate"] < e["monitor_base"]-1e-7 for e in monitors),
                      monitor_candidate_worsens=sum(e["monitor_candidate"] > e["monitor_base"]+1e-7 for e in monitors),
                      monitor_candidate_change=stats([e["monitor_candidate"]-e["monitor_base"] for e in monitors]),
                      monitor_applied_change=stats([e["monitor_actual"]-e["monitor_base"] for e in monitors]))
    if accepted_monitors:
        improved = sum(e["monitor_candidate"] < e["monitor_base"]-1e-7 for e in accepted_monitors)
        worsened = sum(e["monitor_candidate"] > e["monitor_base"]+1e-7 for e in accepted_monitors)
        result.update(accepted_monitor_events=len(accepted_monitors),
                      accepted_monitor_improves=improved, accepted_monitor_worsens=worsened,
                      accepted_monitor_within_1e_7=len(accepted_monitors)-improved-worsened,
                      accepted_monitor_improve_fraction=improved/len(accepted_monitors))
    result["by_phase"] = [dict(phase=p, events=sum(e["phase"] == p for e in events),
                               accepted=sum(e["phase"] == p and e["accepted"] for e in events))
                          for p in range(6)]
    result["interpretation"] = "Repeated diagnostic batches within training runs; events are not independent seed-level evidence. Monitor labels never select updates."
    return result


def check_event(event, record, fitted):
    label = f"{record['stage']}/{record['task']}/{record['seed']}/{record['mode']}/{event['step']}"
    k = event["step"]
    require(1 <= k <= sg.STEPS and (k-1) % sg.PERIOD == 0, label+" step")
    phase = (k-1) // sg.PHASE
    require(event["phase"] == phase and 0 <= phase <= 5, label+" causal phase")
    x = np.asarray(event["features"], dtype=np.float64)
    q0 = np.asarray(event["original_q"], dtype=np.float64)
    q = np.asarray(event["candidate_q"], dtype=np.float64)
    target = np.asarray(event["target_delta"], dtype=np.float64)
    ns = np.asarray(event["block_proposal_norms"], dtype=np.float64)
    require(x.shape == (45,) and all(v.shape == (10,) for v in (q0, q, target, ns)), label+" vector shape")
    require(all(np.isfinite(v).all() for v in (x, q0, q, target, ns)), label+" finite features")
    radius = event["norm_before"]
    require(radius > 0 and (ns > 1e-30).all(), label+" proposal nonzero")
    close(np.linalg.norm(ns), radius, label+" block radius")
    close(q0, ns/radius, label+" original normalized coefficients")
    close(np.linalg.norm(q0), 1., label+" original unit norm")
    require(np.linalg.norm(q) <= 1.+1e-12, label+" candidate radius")
    require(0 <= event["norm_after"] <= radius+2e-5, label+" recorded actual radius")
    pre_loss, grad_norm = record["trace"][k-1]
    require(event["pre_loss"] == pre_loss, label+" trace pre-loss")
    close(x[0], np.log(max(pre_loss, 1e-8)), label+" loss feature")
    require(-1e-12 <= x[1] <= math.log(16)+1e-12, label+" entropy bounds")
    require(0 <= x[2] <= 1 and abs(x[2]*16-round(x[2]*16)) < 1e-12, label+" batch-accuracy bounds")
    close(x[3], np.log(max(min(grad_norm, 1.), 1e-12)), label+" clipped-gradient feature", atol=2e-5, rtol=2e-6)
    close(x[4], np.log(max(radius, 1e-12)), label+" proposal-norm feature")
    close(x[5:15], q0, label+" proposal fractions")
    require((x[15:25] >= math.log(1e-8)-1e-12).all() and (x[15:25] <= 1e-12).all(), label+" gradient-fraction bounds")
    close(float(np.square(np.exp(x[15:25])).sum()), 1., label+" gradient fractions norm", atol=1e-10)
    require((np.abs(x[25:35]) <= 1.).all(), label+" cosine bounds")
    require((x[35:45] >= math.log(1e-12)-1e-12).all(), label+" relative-update bounds")
    accepted = event["candidate_loss"] < event["base_loss"]-1e-7
    require(type(event["accepted"]) is bool and event["accepted"] == accepted, label+" exact guard rule")
    require(event["exact_restore"] == (not accepted), label+" restore flag")
    close(target, q-q0 if accepted else np.zeros(10), label+" unclipped accepted target")
    require(event["actual_loss"] == (event["candidate_loss"] if accepted else event["base_loss"]), label+" accepted loss")
    require(all(np.isfinite(event[key]) and event[key] >= 0 for key in
                ("pre_loss", "base_loss", "candidate_loss", "actual_loss", "monitor_base", "monitor_candidate", "monitor_actual")), label+" loss finiteness")
    require(event["monitor_actual"] == (event["monitor_candidate"] if accepted else event["monitor_base"]), label+" diagnostic actual loss")
    require(event["diagnostic_seconds"] >= 0 and np.isfinite(event["diagnostic_seconds"]), label+" diagnostic time")
    require(event["guard_forwards"] == event["diagnostic_forwards"] == 2, label+" forward counts")
    if record["mode"] == "teacher":
        hist = np.asarray(event["quadratic"])
        require(hist.shape == (17,) and np.isfinite(hist).all(), label+" quadratic history")
        require(np.max(np.diff(hist)) < 1e-8, label+" quadratic monotonicity")
        require(event["jvps"] == 10, label+" teacher JVP count")
    else:
        require(event["quadratic"] is None and event["jvps"] == 0, label+" predicted zero JVP")
        delta = sg.predict(fitted["models"], record["task"], record["mode"], phase, x)
        expected = sg.unit_ball(q0+delta)
        close(q, expected, label+" frozen predictor reproduced", atol=1e-12, rtol=1e-12)


def regenerate_stream(task, seed):
    train = hashlib.sha256()
    monitor = hashlib.sha256()
    rng = np.random.default_rng(700000+seed)
    for k in range(1, sg.STEPS+1):
        batch = pilot.sample(rng, pilot.BATCH, task)
        train.update(bytes.fromhex(pilot.digest(batch)))
        if (k-1) % sg.PERIOD == 0:
            other = pilot.sample(np.random.default_rng(np.random.SeedSequence([909000, seed, k])), 16, task)
            monitor.update(bytes.fromhex(pilot.digest(other)))
    return dict(training=train.hexdigest(), monitor=monitor.hexdigest())


def main():
    start = time.perf_counter()
    for path in OUTPUTS:
        require(not Path(path).exists(), "Refusing to overwrite "+path)
    pilot.worker()
    protocol = sg.check_lock()
    require(protocol["steps"] == sg.STEPS == 1800 and protocol["period"] == sg.PERIOD == 20 and protocol["phase"] == sg.PHASE == 300, "protocol constants")
    require(protocol["fit_seeds"] == list(sg.FIT_SEEDS) and protocol["evaluation_seeds"] == list(sg.EVAL_SEEDS), "fixed seeds")
    require(set(sg.FIT_SEEDS).isdisjoint(sg.EVAL_SEEDS), "fit/evaluation seed separation")
    require(protocol["val_seed"] == sg.VAL_SEED and protocol["ood_seed"] == sg.OOD_SEED, "validation locks")
    require(protocol["features"] == sg.FEATURE_NAMES and len(sg.FEATURE_NAMES) == 45, "feature schema")
    require(set(protocol["sources"]) == set(sg.SOURCES), "source manifest coverage")
    expected_collection = {("collection", t, s, "teacher") for t, s in itertools.product(pilot.TASKS, sg.FIT_SEEDS)}
    expected_eval = {("evaluation", t, s, m) for t, s, m in itertools.product(pilot.TASKS, sg.EVAL_SEEDS, sg.MODES)}
    require(len(expected_collection) == 8 and len(expected_eval) == 120, "fixed job cardinality")
    require(set(map(tuple, protocol["collection_jobs"])) == expected_collection and len(protocol["collection_jobs"]) == 8, "collection jobs")
    require(set(map(tuple, protocol["evaluation_jobs"])) == expected_eval and len(protocol["evaluation_jobs"]) == 120, "evaluation jobs")
    fitted = load("fitted.json")
    evaluation_lock = load("evaluation_lock.json")
    require(evaluation_lock["jobs"] == protocol["evaluation_jobs"], "evaluation job order lock")
    require(evaluation_lock["fitted_sha256"] == tf.sha("fitted.json"), "fitted hash")
    require(evaluation_lock["collection_sha256"] == fitted["inputs"], "collection lock consistency")
    expected_input_paths = {f"collection/{t}_{s}_teacher.json" for t, s in itertools.product(pilot.TASKS, sg.FIT_SEEDS)}
    require(set(fitted["inputs"]) == expected_input_paths and fitted["events"] == 720, "fit uses only all collection runs")
    require(fitted["feature_names"] == sg.FEATURE_NAMES, "fitted feature names")
    for path, digest in fitted["inputs"].items():
        require(tf.sha(path) == digest, "collection changed: "+path)
    for task in pilot.TASKS:
        f = fitted["models"][task]
        require(np.asarray(f["phase_mean"]).shape == (6, 10), "phase mean shape")
        require(np.asarray(f["feature_phase_mean"]).shape == (6, 45), "feature phase mean shape")
        require(np.asarray(f["feature_scale"]).shape == (45,) and min(f["feature_scale"]) >= 1e-6, "feature scaling")
        require(all(np.asarray(f[k]).shape == (45, 10) for k in ("state_weights", "shuffled_weights")), "predictor shape")
        require(f["alpha"] in sg.ALPHAS and f["shuffled_alpha"] in sg.ALPHAS, "ridge grid selection")
        require(len(fitted["cv"][task]) == 4, "four alpha candidates")
        for cv in fitted["cv"][task]:
            require([v["seed"] for v in cv["folds"]] == list(sg.FIT_SEEDS), "seed-held-out CV folds")
    regenerated_fit = sg.fit_models()
    require({k:v for k,v in fitted.items() if k != "fit_seconds"} ==
            {k:v for k,v in regenerated_fit.items() if k != "fit_seconds"}, "exact deterministic refit excluding wall time")
    print("source, protocol and exact refit checks passed", flush=True)
    preflight = load("preflight.json")
    require(len(preflight["rejection"]) == 8 and all(r["exact_weights"] and r["exact_optimizer"] for r in preflight["rejection"]), "8 forced rejection checks")
    require(len(preflight["derivatives"]) == 2 and all(r["forward_exact"] and r["order8_relative_error"] < 2e-5 and r["jvp_directional_error"] < 3e-6 and r["block_gram_error"] < 2e-6 for r in preflight["derivatives"]), "preflight derivative records")
    records, record_hashes, checkpoint_hashes = [], {}, {}
    for stage, expected in (("collection", expected_collection), ("evaluation", expected_eval)):
        expected_paths = {f"{stage}/{task}_{seed}_{mode}.json" for _,task,seed,mode in expected}
        require({str(p) for p in Path(stage).glob("*.json")} == expected_paths, stage+" complete exact record set")
        require({str(p) for p in Path(stage).glob("*.pt")} == {p[:-5]+".pt" for p in expected_paths}, stage+" complete exact checkpoint set")
        for path in sorted(expected_paths):
            r = load(path)
            key = (r["stage"], r["task"], r["seed"], r["mode"])
            require(key in expected and path == f"{key[0]}/{key[1]}_{key[2]}_{key[3]}.json", path+" record identity")
            require(r["steps"] == r["requested"] == 1800 and r["failure"] is None, path+" completed without failure")
            require(r["params"] == 51424, path+" parameter count")
            trace = np.asarray(r["trace"])
            require(trace.shape == (1800, 2) and np.isfinite(trace).all() and (trace >= 0).all(), path+" finite trace")
            scored = r["mode"] not in ("bp", "two")
            require([e["step"] for e in r["events"]] == (list(range(1,1801,20)) if scored else []), path+" event schedule")
            expected_counts = dict(local_vjps=0 if r["mode"] == "bp" else 46800,
                                   full_bp=1800 if r["mode"] == "bp" else 0,
                                   jvp_directions=900 if r["mode"] == "teacher" else 0,
                                   guard_forwards=180 if scored else 0,
                                   diagnostic_forwards=180 if scored else 0)
            require(r["counts"] == expected_counts, path+" operation counts")
            for e in r["events"]:
                check_event(e, r, fitted)
            close(r["diagnostic_seconds"], sum(e["diagnostic_seconds"] for e in r["events"]), path+" diagnostic time sum")
            close(r["seconds_excluding_monitor"], r["seconds"]-r["diagnostic_seconds"], path+" monitor time subtraction")
            require(0 <= r["diagnostic_seconds"] <= r["seconds"] <= r["wall_seconds"], path+" timing bounds")
            if stage == "collection":
                require(r["curve"] == [], path+" collection has no validation")
            else:
                require([v["step"] for v in r["curve"]] == list(range(300,1801,300)), path+" validation schedule")
                require(all(a["seconds"] <= b["seconds"] for a,b in zip(r["curve"],r["curve"][1:])), path+" monotonic timing")
                for point in r["curve"]:
                    for name in ("val", "ood"):
                        v = point[name]
                        if name == "ood" and r["task"] == "memory":
                            require(v is None, path+" no Memory OOD")
                        else:
                            require(len(v) == 3 and type(v[0]) is int and 0 <= v[0] <= v[1] == 512 and np.isfinite(v[2]) and v[2] >= 0, path+" validation metric shape")
            weight_path = path[:-5]+".pt"
            require(tf.sha(weight_path) == r["weights_sha256"], path+" checkpoint hash")
            record_hashes[path] = tf.sha(path)
            checkpoint_hashes[weight_path] = r["weights_sha256"]
            records.append(r)
    require(len(records) == 128, "128 total records")
    print("128 checkpoints and all guard records verified", flush=True)
    streams = {}
    initials = {}
    empty_stream = hashlib.sha256().hexdigest()
    for task, seed in itertools.product(pilot.TASKS, sg.FIT_SEEDS+sg.EVAL_SEEDS):
        got = regenerate_stream(task, seed)
        group = [r for r in records if r["task"] == task and r["seed"] == seed]
        require(len(group) == (1 if seed in sg.FIT_SEEDS else 6), "paired group cardinality")
        require(all(r["stream"] == got["training"] for r in group), "regenerated training stream")
        require(all(r["monitor_stream"] == (empty_stream if r["mode"] in ("bp", "two") else got["monitor"]) for r in group), "regenerated monitor stream")
        if seed not in initials:
            model, _, pars, _ = tf.setup(seed)
            initials[seed] = pilot.digest(pars)
        require(all(r["initial"] == initials[seed] for r in group), "independent regenerated initialization")
        streams[f"{task}_{seed}"] = got
    require(len(streams) == 28, "28 unique task/seed streams")
    print("28 independent training and diagnostic streams verified", flush=True)
    validation_batches = {t:dict(val=pilot.sample(np.random.default_rng(sg.VAL_SEED),512,t),
                                  ood=pilot.sample(np.random.default_rng(sg.OOD_SEED),512,t,True) if t == "addition" else None)
                          for t in pilot.TASKS}
    eval_rows = [r for r in records if r["stage"] == "evaluation"]
    metric_recomputations = 0
    with sdpa_kernel(SDPBackend.MATH):
        for r in eval_rows:
            model, _, _, _ = tf.setup(r["seed"])
            weights = Path("evaluation") / f"{r['task']}_{r['seed']}_{r['mode']}.pt"
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            for key, batch in validation_batches[r["task"]].items():
                if batch is None:
                    continue
                measured = pilot.evaluate(model, batch)
                require(measured == r["curve"][-1][key], str(weights)+" exact final "+key)
                metric_recomputations += 1
    require(metric_recomputations == 180, "180 final metrics")
    print("180 final validation metrics exactly recomputed", flush=True)
    lookup = {(r["task"],r["seed"],r["mode"]):r for r in eval_rows}
    critical = float(student_t.ppf(1.-.05/(2.*4.), 9))
    primary = [paired_contrast(lookup,"addition","state",other,"ood",critical,True) for other in ("phase","shuffled","bp")]
    primary.append(paired_contrast(lookup,"memory","state","bp","val",critical,True))
    passed = all(r["mean"] > 2. and r["ci_lower"] > 0 for r in primary[:3]) and primary[3]["ci_lower"] > -2.
    failed = any(r["mean"] <= 0 for r in primary[:3]) or primary[3]["mean"] <= -2.
    decision = "PASS" if passed else "FAIL" if failed else "UNCERTAIN"
    exploratory = [paired_contrast(lookup,task,"state",other,"val" if task == "memory" else "ood",float(student_t.ppf(.975,9)),False)
                   for task,other in itertools.product(pilot.TASKS,("two","teacher"))]
    panels = []
    for task, mode in itertools.product(pilot.TASKS, sg.MODES):
        group = [lookup[(task,s,mode)] for s in sg.EVAL_SEEDS]
        panels.append(dict(task=task,mode=mode,seeds=list(sg.EVAL_SEEDS),
                           id=metric_stats(group,"val"),ood=metric_stats(group,"ood"),
                           seconds_including_monitor=stats([r["seconds"] for r in group]),
                           seconds_excluding_monitor=stats([r["seconds_excluding_monitor"] for r in group]),
                           wall_seconds=stats([r["wall_seconds"] for r in group]),
                           diagnostic_seconds=stats([r["diagnostic_seconds"] for r in group]),
                           guards=guard_stats([e for r in group for e in r["events"]]),
                           operation_counts={k:sum(r["counts"][k] for r in group) for k in group[0]["counts"]}))
    costs = {}
    for stage in ("collection","evaluation"):
        group = [r for r in records if r["stage"] == stage]
        costs[stage] = dict(runs=len(group),main_optimizer_updates=sum(r["steps"] for r in group),
                            **{k:sum(r["counts"][k] for r in group) for k in group[0]["counts"]},
                            sum_worker_step_seconds=sum(r["seconds"] for r in group),
                            sum_worker_step_seconds_excluding_monitor=sum(r["seconds_excluding_monitor"] for r in group),
                            sum_worker_wall_seconds=sum(r["wall_seconds"] for r in group),
                            diagnostic_seconds=sum(r["diagnostic_seconds"] for r in group))
    costs["total"] = {k:costs["collection"][k]+costs["evaluation"][k] for k in costs["collection"]}
    costs["preflight"] = {k:v for k,v in preflight.items() if k not in ("rejection","derivatives")}
    costs["fit_seconds"] = fitted["fit_seconds"]
    costs["audit_refit_seconds"] = regenerated_fit["fit_seconds"]
    costs["timing_scope"] = "Worker step time includes guards and optional diagnostic monitors, excludes sampling, regular validation and checkpoint I/O. Worker wall time includes those. Concurrent sums are not elapsed experiment wall time. Subtracting monitor time is an accounting estimate, not a separately timed run. Collection/fitting costs remain additional."
    summary = dict(protocol_sha256=tf.sha("protocol.json"),fitted_sha256=tf.sha("fitted.json"),
                   decision=decision,decision_rule=protocol["D"],
                   primary_confidence=dict(family=.95,contrasts=4,per_interval=.9875,df=9,critical=critical,method="paired Student t with Bonferroni correction"),
                   primary_contrasts=primary,exploratory_unadjusted_contrasts=exploratory,
                   panels=panels,costs=costs,fit_cv=fitted["cv"],
                   chosen_alphas={t:dict(state=fitted["models"][t]["alpha"],shuffled=fitted["models"][t]["shuffled_alpha"]) for t in pilot.TASKS},
                   collection_guards=guard_stats([e for r in records if r["stage"] == "collection" for e in r["events"]]),
                   limitations=["Fixed exploratory validation, not independent Test or a novelty claim.",
                                "Intervals quantify paired seed variability conditional on shared finite validation sets; example error is not an independent extra seed sample.",
                                "Same-batch guard ensures its recorded local comparison only; diagnostic monitors do not select weights.",
                                "No equal FLOP or controlled wall-time budget; no efficiency PASS inferred from accuracy.",
                                "Audit recomputes final metrics and stored-event invariants, not all intermediate training states."])
    columns = ["task","seed","mode","id_correct","id_total","id_ce","ood_correct","ood_total","ood_ce",
               "seconds_including_monitor","seconds_excluding_monitor","wall_seconds","diagnostic_seconds","events","accepted","accepted_monitor_improves","accepted_monitor_worsens"]
    lines = ["\t".join(columns)]
    for task,seed,mode in itertools.product(pilot.TASKS,sg.EVAL_SEEDS,sg.MODES):
        r = lookup[(task,seed,mode)]
        idv, ood = r["curve"][-1]["val"], r["curve"][-1]["ood"]
        gs = guard_stats(r["events"])
        values = [task,seed,mode,*idv,*(ood if ood is not None else ("","","")),
                  r["seconds"],r["seconds_excluding_monitor"],r["wall_seconds"],r["diagnostic_seconds"],
                  gs["events"],gs["accepted"],gs.get("accepted_monitor_improves",0),gs.get("accepted_monitor_worsens",0)]
        lines.append("\t".join(str(v) for v in values))
    counts_raw = ("\n".join(lines)+"\n").encode()
    summary_raw = json_bytes(summary)
    audit = dict(status="PASS",runs=128,collection_runs=8,evaluation_runs=120,
                 source_files_verified=len(protocol["sources"]),checkpoint_hashes_verified=len(checkpoint_hashes),
                 raw_record_hashes_verified=len(record_hashes),training_streams_regenerated=28,monitor_streams_regenerated=28,
                 initializations_regenerated=len(initials),final_validation_metrics_recomputed=180,
                 events_checked=sum(len(r["events"]) for r in records),
                 predictor_events_reproduced=sum(len(r["events"]) for r in records if r["mode"] in ("phase","state","shuffled")),
                 teacher_events_checked=sum(len(r["events"]) for r in records if r["mode"] == "teacher"),
                 forced_rejection_cases_verified=8,exact_fit_reproduced=True,fit_seconds_excluded_from_exact_comparison=True,
                 source_sha256=protocol["sources"],audit_source_sha256=tf.sha(Path(__file__)),
                 protocol_sha256=tf.sha("protocol.json"),evaluation_lock_sha256=tf.sha("evaluation_lock.json"),
                 preflight_sha256=tf.sha("preflight.json"),fitted_sha256=tf.sha("fitted.json"),
                 record_sha256=record_hashes,checkpoint_sha256=checkpoint_hashes,streams=streams,
                 initialization_digests={str(k):v for k,v in initials.items()},
                 outputs_sha256={"counts.tsv":sha_bytes(counts_raw),"summary.json":sha_bytes(summary_raw)},
                 costs=costs,statistical_decision=decision,test_generated=False,test_evaluated=False,
                 verification_scope="Full source/input/output hashes, regenerated data and final metrics; recorded per-step invariants and existing forced-rejection preflight. No independent reconstruction of every intermediate weight or optimizer state.",
                 seconds=time.perf_counter()-start)
    audit_raw = json_bytes(audit)
    for name, raw in (("counts.tsv",counts_raw),("summary.json",summary_raw),("audit.json",audit_raw)):
        with Path(name).open("xb") as handle:
            handle.write(raw)
    print(json.dumps(dict(audit="PASS",runs=128,metrics=180,decision=decision,primary=primary,costs=costs)),flush=True)


if __name__ == "__main__":
    main()
