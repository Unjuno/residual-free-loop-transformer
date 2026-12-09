"""Independent aggregate audit from fixed files; no imports of study evaluator.

No training, gradient evaluation, or model Test evaluation is performed.
"""
import hashlib
import json
import math
import statistics as stats
from pathlib import Path
from scipy.special import betainc

R = Path(__file__).resolve().parents[1]
load = lambda p: json.loads((R / p).read_text())
sha = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest()


def close(a, b, where=''):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            close(a[k], b[k], where + '/' + k)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, where + '/' + str(i))
    elif isinstance(a, (float, int)) and not isinstance(a, bool):
        assert math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12), (where, a, b)
    else:
        assert a == b, (where, a, b)


def multiplier(n, primary):
    # Student-t positive survival function via regularized incomplete beta.
    target = .05 / 12 if primary else .025
    df = n - 1
    lo, hi = 0., 100.
    for _ in range(100):
        x = (lo + hi) / 2
        survival = .5 * float(betainc(df/2, .5, df/(df + x*x)))
        if survival > target:
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


def comparison(a, b, primary):
    d = [x-y for x, y in zip(a, b)]
    n = len(d)
    assert n == 10
    mean = stats.mean(d)
    se = stats.stdev(d) / math.sqrt(n)
    k = multiplier(n, primary)
    return dict(n=n, mean=mean, interval=[mean-k*se, mean+k*se],
                standard_error=se, coverage_factor=k, primary=primary,
                wins=sum(x>0 for x in d), ties=sum(x==0 for x in d),
                losses=sum(x<0 for x in d), differences=d)


def main():
    p, selection, lock, test, summary = [load(n) for n in
        ('protocol.json', 'selection_lock.json', 'test_lock.json',
         'test_results.json', 'summary.json')]
    assert selection['protocol_sha256'] == lock['protocol_sha256'] == sha('protocol.json')
    assert lock['selection_sha256'] == sha('selection_lock.json')
    assert test['test_lock_sha256'] == sha('test_lock.json')
    assert sha('screen_summary.json') == selection['screen_summary_sha256']
    pf = load('preflight.json')
    assert pf['passed'] and pf['sources'] == p['sources']
    for path, digest in p['sources'].items():
        assert sha(path) == digest
    names = {k: selection[k] for k in ('baseline', 'backward', 'forward')}
    assert names == summary['selection']
    assert set(p['screen_seeds']).isdisjoint(p['confirm_seeds'])
    assert set(p['validation'][:2]).isdisjoint(p['test'][:2])
    records, raw_hashes, checkpoints = {}, {}, {}
    phase_counts = {}
    for phase in ('screen', 'confirm'):
        jobs = load(phase+'/jobs.json')
        completion = load(phase+'/completion.json')
        assert jobs['protocol_sha256'] == completion['protocol_sha256'] == sha('protocol.json')
        assert not completion['failures']
        assert not list((R/phase).glob('*.failure.json'))
        seeds = p[phase+'_seeds'] if phase == 'screen' else p['confirm_seeds']
        modes = list(p['configurations']) if phase == 'screen' else list(names.values())
        expected = {(s, n) for s in seeds for n in modes}
        assert {(j[1], j[2]) for j in jobs['jobs']} == expected
        assert len(jobs['jobs']) == len(expected) == completion['jobs']
        total = 0
        streams = {}
        for _, seed, name, end in jobs['jobs']:
            path = f'{phase}/{seed}_{name}.json'
            row = load(path)
            raw_hashes[path] = sha(path)
            if phase == 'screen':
                assert raw_hashes[path] == selection['screen_record_sha256'][f'{seed}_{name}']
            assert row['config'] == p['configurations'][name]
            assert row['completed'] == row['requested'] == end
            assert row['failure'] is None
            assert end == (3600 if phase == 'confirm' and name == names['baseline'] else 1800)
            trace = row['trace']
            assert len(trace) == end and [x['step'] for x in trace] == list(range(1,end+1))
            assert all(math.isfinite(x['loss']) and math.isfinite(x['grad_norm']) for x in trace)
            cp_times = {}
            cumulative = 0.
            chain = hashlib.sha256()
            for t in trace:
                cumulative += t['cpu']
                cp_times[t['step']] = cumulative
                chain.update(bytes.fromhex(t['batch_sha']))
            close(cumulative, row['total_cpu'])
            assert chain.hexdigest() == row['stream']
            first = [x['batch_sha'] for x in trace[:1800]]
            if seed in streams:
                assert first == streams[seed][1] and row['initial'] == streams[seed][0]
            else:
                streams[seed] = (row['initial'], first)
            for cp in row['checkpoints']:
                file_path = phase+'/'+cp['path']
                assert sha(file_path) == cp['sha256']
                close(cp_times[cp['step']], cp['cpu'])
                checkpoints[file_path] = cp
            assert row['final'] == row['checkpoints'][[x['step'] for x in row['checkpoints']].index(1800)] or phase == 'screen'
            total += end
            # Discard large traces after local checks.
            row.pop('trace')
            records[phase, seed, name] = row
        assert total == completion['updates']
        phase_counts[phase] = dict(runs=len(jobs['jobs']), updates=total)
    assert phase_counts == {'screen': {'runs':128,'updates':230400}, 'confirm':{'runs':30,'updates':72000}}
    assert len(records) == 158 and sum(x['updates'] for x in phase_counts.values()) == 302400
    assert lock['test_n'] == 2048 and lock['test_seeds'] == p['test'][:2]
    assert lock['all_training_complete'] and not lock['test_generated']
    assert set(lock['models']) == set(test['models'])
    for key, info in lock['models'].items():
        cp = checkpoints['confirm/'+key]
        assert info['checkpoint'] == cp
        assert info['name'] == cp['path'].split('_', 1)[1].rsplit('_',1)[0]
        for metric in test['models'][key].values():
            assert isinstance(metric[0],int) and 0 <= metric[0] <= metric[1] == 2048
            assert math.isfinite(metric[2]) and metric[2] >= 0
    expected_matches = []
    for seed in p['confirm_seeds']:
        bp = records['confirm',seed,names['baseline']]
        for family in ('backward','forward'):
            candidate = records['confirm',seed,names[family]]['final']
            budget = candidate['cpu']
            cs = bp['checkpoints']
            floor = max((c for c in cs if c['cpu']<=budget), key=lambda c:c['step'])
            ceil = min((c for c in cs if c['cpu']>=budget), key=lambda c:c['step'])
            expected_matches.append(dict(seed=seed,family=family,candidate=candidate['path'],
                budget=budget,matched=True,floor=floor['path'],ceiling=ceil['path'],
                floor_step=floor['step'],ceiling_step=ceil['step'],
                floor_cpu=floor['cpu'],ceiling_cpu=ceil['cpu']))
    close(expected_matches,lock['matches'])
    close(expected_matches,summary['matches'])
    acc = lambda path, split:100*test['models'][path][split][0]/2048
    arms = {}
    for name in names.values():
        rows = [records['confirm',s,name] for s in p['confirm_seeds']]
        ids = [acc(r['final']['path'],'test_id') for r in rows]
        oods = [acc(r['final']['path'],'test_ood') for r in rows]
        cpu = [r['final']['cpu'] for r in rows]
        ratios = [r['final']['cpu']/records['confirm',r['seed'],names['baseline']]['final']['cpu'] for r in rows]
        arms[name] = dict(id_mean=stats.mean(ids),ood_mean=stats.mean(oods),id_values=ids,ood_values=oods,
            ood_range=[min(oods),max(oods)],cpu_median=stats.median(cpu),cpu_range=[min(cpu),max(cpu)],
            cpu_ratio_median=stats.median(ratios),cpu_ratio_range=[min(ratios),max(ratios)],params=rows[0]['params'])
    close(arms, summary['arms'])
    comparisons, adoption = {}, {}
    for family in ('backward','forward'):
        name = names[family]
        for split,label in [('test_ood','eq_ood'),('test_id','eq_id')]:
            a=[acc(records['confirm',s,name]['final']['path'],split) for s in p['confirm_seeds']]
            b=[acc(records['confirm',s,names['baseline']]['final']['path'],split) for s in p['confirm_seeds']]
            comparisons[family+'_'+label]=comparison(a,b,True)
        ms=[m for m in expected_matches if m['family']==family]
        for kind,label,primary in [('ceiling','ceiling_ood',True),('floor','floor_ood_descriptive',False)]:
            comparisons[family+'_'+label]=comparison([acc(m['candidate'],'test_ood') for m in ms],
                [acc(m[kind],'test_ood') for m in ms],primary)
        eq=comparisons[family+'_eq_ood'];ident=comparisons[family+'_eq_id'];budget=comparisons[family+'_ceiling_ood']
        gates=dict(eq_ood_mean_gt2=eq['mean']>2.,eq_ood_lower_gt0=eq['interval'][0]>0.,
            eq_id_lower_gt_minus2=ident['interval'][0]>-2.,all_budget_pairs=len(ms)==10,
            ceiling_ood_lower_gt0=len(ms)==10 and budget['interval'][0]>0.,
            cpu_ratio_median_le1_10=arms[name]['cpu_ratio_median']<=1.10)
        adoption[family]=dict(name=name,gates=gates,adopt=all(gates.values()),
            quality_status='PASS' if eq['interval'][0]>0 else 'FAIL' if eq['interval'][1]<=0 else 'UNCERTAIN')
    close(comparisons,summary['comparisons'])
    close(adoption,summary['adoption'])
    audit=load('audit.json')
    assert audit['passed'] and audit['runs']==158 and audit['training_updates']==302400
    assert audit['weights_sha_verified']==len(checkpoints)==468
    assert audit['test_models']==len(test['models']) and audit['test_metrics']==2*len(test['models'])
    assert not any(audit['exact_train_eval_overlap'].values()) and not any(audit['exact_eval_pair_overlap'].values())
    assert audit['preflight_updates']==pf['total_optimizer_updates']==8
    out=dict(passed=True,review_scope='Independent saved-count/hash/aggregate recomputation; no new training or Test evaluation',
        sources_unchanged=True,source_bound_preflight=True,phase_counts=phase_counts,total_runs=158,training_updates=302400,
        preflight_updates=8,failures=0,raw_record_hashes_verified=len(raw_hashes),checkpoint_hashes_verified=len(checkpoints),
        test_models=len(test['models']),test_metrics=2*len(test['models']),budget_matches=20,
        selected=names,arms=arms,comparisons=comparisons,adoption=adoption,
        t_quantile_method='100 bisection iterations of regularized incomplete-beta Student-t survival; no study evaluator import',
        input_hashes={n:sha(n) for n in ['protocol.json','preflight.json','selection_lock.json','test_lock.json','test_results.json','summary.json','audit.json']},
        raw_record_hashes=raw_hashes,review_script_sha256=sha('notes/final_review_check.py'),
        optimizer_updates_this_review=0,gradient_evaluations_this_review=0,test_evaluations_this_review=0,
        limitations='Counts and file identities rechecked; no independent model inference or full optimizer trajectory replay. Data overlap fields checked against main audit, not independently regenerated here.')
    path=R/'notes/final_review.json'
    assert not path.exists()
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:out[k] for k in ['passed','total_runs','training_updates','checkpoint_hashes_verified','test_models','test_metrics','budget_matches','adoption']},indent=2))
    print('final_review_sha256',sha('notes/final_review.json'))


if __name__=='__main__':
    main()
