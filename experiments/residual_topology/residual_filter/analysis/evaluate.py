"""Locked selection, independent confirmation, conservative CPU-budget audit."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine as e
import numpy as np
import torch
from scipy.stats import t as student_t
from torch.nn.attention import sdpa_kernel, SDPBackend


def load_model(phase, name, seed, cp):
    path = e.ROOT / phase / cp['path']
    assert e.sha(path) == cp['sha256']
    m = e.SearchModel(seed, e.CONFIGS[name])
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['config'] == e.CONFIGS[name] and state['step'] == cp['step']
    m.load_state_dict(state['model'])
    m.t = state['step']
    m.ema = np.asarray(state['controller_ema'], dtype=np.float64)
    m.gains = np.asarray(state['controller_gains'], dtype=np.float64)
    assert e.pilot.digest(m.parameters()) == cp['state_sha']
    return m


def read_runs(phase):
    e.locked()
    folder = e.ROOT / phase
    assert not list(folder.glob('*.failure.json')), 'Preserve failures; do not select past them'
    jobs = json.loads((folder / 'jobs.json').read_text())['jobs']
    completion = json.loads((folder / 'completion.json').read_text())
    assert completion['jobs'] == len(jobs)
    rows = []
    for _, seed, name, end in jobs:
        r = json.loads((folder / f'{seed}_{name}.json').read_text())
        assert r['phase'] == phase and r['seed'] == seed and r['name'] == name
        assert r['config'] == e.CONFIGS[name] and r['completed'] == r['requested'] == end
        assert r['failure'] is None and len(r['trace']) == end
        assert [x['step'] for x in r['trace']] == list(range(1,end+1))
        assert all(math.isfinite(x['loss']) and math.isfinite(x['grad_norm']) and x['cpu']>=0 and x['wall']>=0 for x in r['trace'])
        assert abs(sum(x['cpu'] for x in r['trace'])-r['total_cpu'])<1e-8
        assert abs(sum(x['cpu'] for x in r['trace'][:e.STEPS])-r['final']['cpu'])<1e-8
        for cp in r['checkpoints']:
            assert e.sha(folder/cp['path']) == cp['sha256']
        rows.append(r)
    for seed in sorted({r['seed'] for r in rows}):
        group = [r for r in rows if r['seed']==seed]
        assert len({r['initial'] for r in group})==1
        assert len({r['final']['stream'] for r in group})==1
        expected = e.SearchModel(seed,e.CONFIGS['bp_lr100']).base_initial
        assert group[0]['initial']==expected
    return rows


def select():
    rows = read_runs('screen')
    assert len(rows)==128
    val = e.pilot.sample(np.random.default_rng(e.VAL_ID),1024,'addition')
    ood = e.pilot.sample(np.random.default_rng(e.VAL_OOD),1024,'addition',True)
    for r in rows:
        m=load_model('screen',r['name'],r['seed'],r['final'])
        assert e.pilot.evaluate(m,val)==r['final']['id']
        assert e.pilot.evaluate(m,ood)==r['final']['ood']
    summaries=[]
    by_name={}
    for name,c in e.CONFIGS.items():
        rs=sorted([r for r in rows if r['name']==name],key=lambda x:x['seed'])
        assert [r['seed'] for r in rs]==list(e.SCREEN_SEEDS)
        ids=[100*r['final']['id'][0]/r['final']['id'][1] for r in rs]
        oods=[100*r['final']['ood'][0]/r['final']['ood'][1] for r in rs]
        cpu=[r['final']['cpu'] for r in rs]
        summary=dict(name=name,family=c['family'],id_mean=float(np.mean(ids)),
            ood_mean=float(np.mean(oods)),id_values=ids,ood_values=oods,
            cpu_median=float(np.median(cpu)),cpu_range=[min(cpu),max(cpu)],
            params=rs[0]['params'],config=c)
        summaries.append(summary);by_name[name]=summary
    rank=lambda x:(-x['ood_mean'],-x['id_mean'],x['name'])
    default_id=by_name['bp_lr100']['id_mean']
    bs=[r for r in summaries if r['family']=='baseline' and r['id_mean']>=default_id-2.]
    baseline=min(bs,key=rank)
    chosen={}; eligibility={}
    for family in ('backward','forward'):
        all_rows=[r for r in summaries if r['family']==family]
        eligible=[r for r in all_rows if r['id_mean']>=baseline['id_mean']-2.]
        winner=min(eligible or all_rows,key=rank)
        chosen[family]=winner['name']
        eligibility[family]=dict(eligible_names=[r['name'] for r in eligible],
                                  selected_eligible=bool(eligible))
    e.dump(e.ROOT/'screen_summary.json',dict(rows=sorted(summaries,key=rank),
        weights_verified=len(rows),metrics_recomputed=2*len(rows)))
    lock=dict(protocol_sha256=e.sha(e.ROOT/'protocol.json'),
        screen_summary_sha256=e.sha(e.ROOT/'screen_summary.json'),
        screen_record_sha256={f"{r['seed']}_{r['name']}":e.sha(e.ROOT/'screen'/f"{r['seed']}_{r['name']}.json") for r in rows},
        baseline=baseline['name'],**chosen,eligibility=eligibility,
        validation_sha=[e.pilot.digest(val),e.pilot.digest(ood)],
        confirmation_seeds=e.CONFIRM_SEEDS,test_generated=False)
    e.dump(e.ROOT/'selection_lock.json',lock)
    print('SELECTED',lock['baseline'],lock['backward'],lock['forward'],flush=True)


def paired(a,b,primary=True):
    d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
    n=len(d)
    if n<2:
        return dict(n=n,mean=float(d.mean()) if n else None,interval=None,primary=False)
    mean=float(d.mean()); se=float(d.std(ddof=1)/math.sqrt(n))
    multiplier=float(student_t.ppf(1-.05/12 if primary else .975,n-1))
    return dict(n=n,mean=mean,interval=[mean-multiplier*se,mean+multiplier*se],
        standard_error=se,coverage_factor=multiplier,primary=primary,
        wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
        differences=d.tolist())


def data_audit(rows, eval_sets):
    """Exact ordered bytes and task-relevant unordered-value multiplicities."""
    exact_sets={}; bag_sets={}; bag_hops_sets={}
    def keys(batch):
        arr=[x.numpy() for x in batch]
        dst=arr[1]
        counts=np.stack([(dst==k).sum(1) for k in range(4)],axis=1)
        hops=(arr[3]*np.array([1,2,4])).sum(1).astype(int)
        for i in range(len(dst)):
            exact=hashlib.sha256(b''.join(x[i].tobytes() for x in arr)).digest()
            bag=tuple(int(v) for v in counts[i])
            yield exact,bag,bag+(int(hops[i]),)
    eval_keys={name:list(keys(b)) for name,b in eval_sets.items()}
    for name,ks in eval_keys.items():
        exact_sets[name]={x[0] for x in ks};bag_sets[name]={x[1] for x in ks};bag_hops_sets[name]={x[2] for x in ks}
    seen={name:set() for name in eval_sets}
    train_bags=set(); train_bag_hops=set();draws=0;stream_checks=[]
    for seed in sorted({r['seed'] for r in rows}):
        group=[r for r in rows if r['seed']==seed]
        end=max(r['completed'] for r in group)
        ref=max(group,key=lambda r:r['completed'])
        rng=np.random.default_rng(700000+seed);chain=hashlib.sha256()
        for i in range(end):
            b=e.pilot.sample(rng,16,'addition');bh=e.pilot.digest(b)
            assert bh==ref['trace'][i]['batch_sha']
            chain.update(bytes.fromhex(bh))
            for r in group:
                if i<r['completed']:
                    assert r['trace'][i]['batch_sha']==bh
            ks=list(keys(b));exact={x[0] for x in ks}
            for name in eval_sets:
                seen[name].update(exact & exact_sets[name])
            train_bags.update(x[1] for x in ks);train_bag_hops.update(x[2] for x in ks)
            draws+=16
        assert chain.hexdigest()==ref['stream']
        stream_checks.append(dict(seed=seed,steps=end,stream=chain.hexdigest()))
    names=list(eval_sets)
    return dict(draws_regenerated=draws,streams=stream_checks,
        exact_train_eval_overlap={k:len(v) for k,v in seen.items()},
        exact_eval_pair_overlap={a+'__'+b:len(exact_sets[a]&exact_sets[b]) for j,a in enumerate(names) for b in names[j+1:]},
        eval_unique_ordered={k:len(v) for k,v in exact_sets.items()},
        train_unique_value_multisets=len(train_bags),train_unique_multiset_hops=len(train_bag_hops),
        eval_multiset_train_seen_examples={k:sum(x[1] in train_bags for x in v) for k,v in eval_keys.items()},
        eval_multiset_hops_train_seen_examples={k:sum(x[2] in train_bag_hops for x in v) for k,v in eval_keys.items()},
        definition='Multiset is counts of dst values0,1,2,3 across16tokens, ignores token/source ordering; second key adds hops bits. This structural support overlap is not byte leakage and makes no claim of unseen mathematical problem types.')


def test():
    selection=json.loads((e.ROOT/'selection_lock.json').read_text())
    assert selection['protocol_sha256']==e.sha(e.ROOT/'protocol.json')
    rows=read_runs('confirm');assert len(rows)==30
    baseline=selection['baseline'];by={(r['seed'],r['name']):r for r in rows}
    matches=[];models={}
    def add(seed,name,cp):
        key=cp['path'];models[key]=dict(seed=seed,name=name,checkpoint=cp)
        return key
    for seed in e.CONFIRM_SEEDS:
        bp=by[seed,baseline];add(seed,baseline,bp['final'])
        for family in ('backward','forward'):
            name=selection[family];r=by[seed,name];budget=r['final']['cpu']
            candidate_key=add(seed,name,r['final'])
            checkpoints=sorted(bp['checkpoints'],key=lambda c:c['step'])
            assert all(b['cpu']>a['cpu'] for a,b in zip(checkpoints,checkpoints[1:]))
            if budget<checkpoints[0]['cpu'] or budget>checkpoints[-1]['cpu']:
                match=dict(seed=seed,family=family,candidate=candidate_key,budget=budget,
                           matched=False,reason='below500' if budget<checkpoints[0]['cpu'] else 'above3600')
            else:
                floor=max([c for c in checkpoints if c['cpu']<=budget],key=lambda c:c['step'])
                ceiling=min([c for c in checkpoints if c['cpu']>=budget],key=lambda c:c['step'])
                match=dict(seed=seed,family=family,candidate=candidate_key,budget=budget,matched=True,
                    floor=add(seed,baseline,floor),ceiling=add(seed,baseline,ceiling),
                    floor_step=floor['step'],ceiling_step=ceiling['step'],
                    floor_cpu=floor['cpu'],ceiling_cpu=ceiling['cpu'])
            matches.append(match)
    lock=dict(selection_sha256=e.sha(e.ROOT/'selection_lock.json'),
        protocol_sha256=e.sha(e.ROOT/'protocol.json'),test_seeds=[e.TEST_ID,e.TEST_OOD],
        test_n=2048,models=models,matches=matches,all_training_complete=True,
        test_generated=False,rule='ceiling receives >= candidate recorded training CPU time; floor descriptive; no accuracy-based checkpoint selection')
    e.dump(e.ROOT/'test_lock.json',lock)
    # Only now generate and evaluate the new Test sets.
    batches={'test_id':e.pilot.sample(np.random.default_rng(e.TEST_ID),2048,'addition'),
             'test_ood':e.pilot.sample(np.random.default_rng(e.TEST_OOD),2048,'addition',True)}
    results={}
    for key,info in models.items():
        m=load_model('confirm',info['name'],info['seed'],info['checkpoint'])
        results[key]={name:e.pilot.evaluate(m,b) for name,b in batches.items()}
    e.dump(e.ROOT/'test_results.json',dict(test_lock_sha256=e.sha(e.ROOT/'test_lock.json'),
        batch_sha256={k:e.pilot.digest(v) for k,v in batches.items()},models=results))
    primary={};arms={}
    accuracy=lambda key,split:100*results[key][split][0]/results[key][split][1]
    for name in [baseline,selection['backward'],selection['forward']]:
        rs=[by[s,name] for s in e.CONFIRM_SEEDS]
        ids=[accuracy(r['final']['path'],'test_id') for r in rs]
        oods=[accuracy(r['final']['path'],'test_ood') for r in rs]
        cpu=[r['final']['cpu'] for r in rs]
        ratios=[r['final']['cpu']/by[r['seed'],baseline]['final']['cpu'] for r in rs]
        arms[name]=dict(id_mean=float(np.mean(ids)),ood_mean=float(np.mean(oods)),
            id_values=ids,ood_values=oods,ood_range=[min(oods),max(oods)],
            cpu_median=float(np.median(cpu)),cpu_range=[min(cpu),max(cpu)],
            cpu_ratio_median=float(np.median(ratios)),cpu_ratio_range=[min(ratios),max(ratios)],params=rs[0]['params'])
    adoption={}
    for family in ('backward','forward'):
        name=selection[family]
        for split,label in [('test_ood','eq_ood'),('test_id','eq_id')]:
            a=[accuracy(by[s,name]['final']['path'],split) for s in e.CONFIRM_SEEDS]
            b=[accuracy(by[s,baseline]['final']['path'],split) for s in e.CONFIRM_SEEDS]
            primary[family+'_'+label]=paired(a,b)
        ms=[m for m in matches if m['family']==family and m['matched']]
        primary[family+'_ceiling_ood']=paired([accuracy(m['candidate'],'test_ood') for m in ms],
            [accuracy(m['ceiling'],'test_ood') for m in ms],primary=len(ms)==10)
        primary[family+'_floor_ood_descriptive']=paired([accuracy(m['candidate'],'test_ood') for m in ms],
            [accuracy(m['floor'],'test_ood') for m in ms],primary=False)
        eq=primary[family+'_eq_ood'];ident=primary[family+'_eq_id'];budget=primary[family+'_ceiling_ood']
        gates=dict(eq_ood_mean_gt2=eq['mean']>2.,eq_ood_lower_gt0=eq['interval'][0]>0.,
            eq_id_lower_gt_minus2=ident['interval'][0]>-2.,all_budget_pairs=len(ms)==10,
            ceiling_ood_lower_gt0=bool(len(ms)==10 and budget['interval'][0]>0.),
            cpu_ratio_median_le1_10=arms[name]['cpu_ratio_median']<=1.10)
        adoption[family]=dict(name=name,gates=gates,adopt=all(gates.values()),
            quality_status='PASS' if eq['interval'][0]>0 else 'FAIL' if eq['interval'][1]<=0 else 'UNCERTAIN')
    e.dump(e.ROOT/'summary.json',dict(selection={k:selection[k] for k in ('baseline','backward','forward')},
         arms=arms,comparisons=primary,adoption=adoption,matches=matches))
    screen=read_runs('screen')
    sets={'validation_id':e.pilot.sample(np.random.default_rng(e.VAL_ID),1024,'addition'),
          'validation_ood':e.pilot.sample(np.random.default_rng(e.VAL_OOD),1024,'addition',True),**batches}
    audit=data_audit(screen+rows,sets)
    assert not any(audit['exact_train_eval_overlap'].values())
    assert not any(audit['exact_eval_pair_overlap'].values())
    audit.update(passed=True,runs=158,screen_runs=128,confirm_runs=30,
        training_updates=sum(r['completed'] for r in screen+rows),
        preflight_updates=json.loads((e.ROOT/'preflight.json').read_text())['total_optimizer_updates'],
        weights_sha_verified=sum(len(r['checkpoints']) for r in screen+rows),
        test_models=len(models),test_metrics=2*len(models),
        test_lock_sha256=e.sha(e.ROOT/'test_lock.json'),
        limitations='No full optimizer trajectory replay; 10 confirmation seeds conditional on common fixed Test; observational process CPU budget; no GPU or real-data benchmark.')
    e.dump(e.ROOT/'audit.json',audit)
    print('CONFIRM COMPLETE',json.dumps(adoption),flush=True)


if __name__=='__main__':
    e.pilot.worker()
    with sdpa_kernel(SDPBackend.MATH):
        if sys.argv[1]=='select':select()
        elif sys.argv[1]=='test':test()
        else:raise ValueError(sys.argv[1])
