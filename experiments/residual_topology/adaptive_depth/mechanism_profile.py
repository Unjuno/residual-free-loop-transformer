"""Posthoc descriptive timing-of-stopping profile, no training or selection.

Reads existing adaptive-arm traces only. This was requested after all main
results, audit, and isolated timings were known; it is not a preregistered test.
"""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

MODES = ('adapt_010', 'adapt_003', 'hybrid_010')
BINS = tuple((start, start + 299) for start in range(1, 1801, 300))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(rows):
    assert rows
    threshold = [r for r in rows if r['stop'] == 'threshold']
    early = [r for r in threshold if r['rounds'] < 8]
    fallback = [r for r in rows if r['stop'] == 'exact_prefix_fallback']
    exact_depth = [r for r in rows if r['rounds'] == 8]
    return dict(observed_updates=len(rows),
                mean_rounds=statistics.mean(r['rounds'] for r in rows),
                threshold_stop_steps=len(threshold),
                threshold_stop_rate=len(threshold)/len(rows),
                early_threshold_stop_steps=len(early),
                early_threshold_stop_rate=len(early)/len(rows),
                early_threshold_min_step=min((r['step'] for r in early), default=None),
                early_threshold_max_step=max((r['step'] for r in early), default=None),
                early_threshold_round_histogram=dict(sorted(Counter(str(r['rounds']) for r in early).items())),
                threshold_min_step=min((r['step'] for r in threshold), default=None),
                threshold_max_step=max((r['step'] for r in threshold), default=None),
                threshold_at_exact_depth_steps=sum(r['rounds']==8 for r in threshold),
                fallback_steps=len(fallback),
                fallback_rate=len(fallback)/len(rows),
                exact_depth_steps=len(exact_depth),
                exact_gradient_steps=len(exact_depth)+len(fallback),
                exact_gradient_rate=(len(exact_depth)+len(fallback))/len(rows))


def main():
    destination = Path('mechanism_profile.json')
    assert not destination.exists(), 'Preserve the existing posthoc result.'
    protocol = json.loads(Path('protocol.json').read_text())
    audit = json.loads(Path('audit.json').read_text())
    assert audit['passed'] and audit['completed'] == 112 and audit['main_updates'] == 201600
    assert audit['protocol_sha256'] == sha('protocol.json')
    assert protocol['steps'] == 1800
    input_hashes, traces, per_seed, aggregate = {}, {}, [], []
    for task, seeds in protocol['seeds'].items():
        for mode in MODES:
            combined = []
            for seed in seeds:
                path = Path('runs')/f'{task}_{seed}_{mode}.json'
                record = json.loads(path.read_text())
                assert record['failure'] is None and record['steps'] == 1800
                assert (record['task'],record['seed'],record['mode']) == (task,seed,mode)
                rows = record['trace']
                assert [r['step'] for r in rows] == list(range(1,1801))
                input_hashes[str(path)] = sha(path)
                traces[task,seed,mode] = rows
                combined.extend(rows)
                bins = [dict(first_step=lo,last_step=hi,**describe([r for r in rows if lo<=r['step']<=hi])) for lo,hi in BINS]
                per_seed.append(dict(task=task, seed=seed, mode=mode, **describe(rows), bins=bins))
            bins = [dict(first_step=lo,last_step=hi,**describe([r for r in combined if lo<=r['step']<=hi])) for lo,hi in BINS]
            aggregate.append(dict(task=task, mode=mode, seeds=seeds, **describe(combined), bins=bins))
    hybrid = next(row for row in aggregate if row['task']=='addition' and row['mode']=='hybrid_010')
    assert hybrid['early_threshold_stop_steps'] == 840
    early_updates_by_bin = [row['early_threshold_stop_steps'] for row in hybrid['bins']]
    hybrid['fraction_of_all_early_stops_by_bin'] = [count/840 for count in early_updates_by_bin]
    last = hybrid['early_threshold_max_step']
    hybrid['strictly_after_last_early_stop'] = describe([
        r for seed in protocol['seeds']['addition']
        for r in traces['addition',seed,'hybrid_010'] if r['step']>last]) if last<1800 else None
    output = dict(date_jst='2026-12-09',
                  status='Posthoc descriptive analysis after main outcomes, audit and isolated timing; no additional training.',
                  definitions={
                    'bin':'Inclusive update-number range; first bin is updates 1 through 300.',
                    'threshold_stop':'Logged stopping reason equals threshold, including a threshold hit at round 8.',
                    'early_threshold_stop':'Threshold stop with fewer than 8 iterative rounds; hybrid threshold stops are always early.',
                    'fallback':'Exact local reverse propagation through the remaining prefix after hybrid reaches 4 rounds without satisfying the threshold.',
                    'exact_gradient':'Eight iterative rounds, or hybrid exact prefix fallback; exactness in real arithmetic.',
                    'rates':'Counts divided by observed updates in that row; aggregate bins pool all locked seeds equally.',
                    'min_max':'Minimum/maximum update number among observed events; null when there are no events.',
                    'no_cost_claim':'Fewer rounds alone do not establish lower computational cost; existing isolated timing found hybrid slower than BP.'},
                  protocol_sha256=sha('protocol.json'), audit_sha256=sha('audit.json'),
                  source_sha256=sha(__file__), input_sha256=input_hashes,
                  per_seed=per_seed, aggregate=aggregate,
                  discussion={
                    'fact_scope':'Only the recorded trajectories are characterized. Update numbers are shared within the locked 1800-update schedule.',
                    'hypothesis':'A short phase of approximate gradients followed by exact BP might reproduce some hybrid benefit without paying iterative screening costs throughout training.',
                    'not_established':['Timing concentration does not prove early approximation caused the observed OOD difference.',
                                       'A fixed schedule does not use the same state-dependent decision rule and can follow different trajectories.',
                                       'A cutoff inferred from these traces is posthoc; it requires new-seed evaluation with the cutoff frozen before training.',
                                       'Existing six-seed hybrid superiority is not confirmed by its multiplicity-adjusted interval, despite passing the separate noninferiority quality gate.',
                                       'No scheduled-control training, cutoff search, or test evaluation was performed.'],
                    'prospective_control':'Compare ordinary BP, the locked hybrid rule, a fixed early k4 then exact BP schedule, and a matched-number random-in-time k4 schedule on new seeds and matched total-update/data conditions. Include isolated and end-to-end costs. This is a proposal, not an executed experiment.'})
    destination.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'addition_hybrid':hybrid,'per_seed_hybrid':[
        {key:row[key] for key in ('seed','early_threshold_stop_steps','early_threshold_stop_rate','threshold_min_step','threshold_max_step')}
        for row in per_seed if row['task']=='addition' and row['mode']=='hybrid_010']},indent=2))


if __name__ == '__main__':
    main()
