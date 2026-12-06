"""Report all complete matched panels; no best-cell selection."""
import json, pathlib, sys, collections, math, csv, hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
records=json.loads((ROOT/'test_results.json').read_text())
protocol=json.loads((ROOT/'protocol.json').read_text())
rows=[]
for r in records:
    j=r['job']; w=ROOT/'runs'/(j['id']+'.pt')
    assert hashlib.sha256(w.read_bytes()).hexdigest()==r['weight_sha256']
    pred=np.load(ROOT/'predictions'/(j['id']+'.npz'))
    assert int((pred['prediction']==pred['target']).sum())==r['test']['correct']
    if r['ood'] is not None:
        assert int((pred['ood_prediction']==pred['ood_target']).sum())==r['ood']['correct']
    rows.append(dict(id=j['id'],seed=j['seed'],task=j['task'],route=j['route_id'],stages=' / '.join(j['stages'][0]),residual=j['residual'],mode=j['mode'],parameters=r['parameters'],steps=r['updates'],train_pct=100*r['train']['accuracy'],val_pct=100*r['validation']['accuracy'],test_pct=100*r['test']['accuracy'],ood_pct=None if r['ood'] is None else 100*r['ood']['accuracy'],train_loss=r['train']['loss'],val_loss=r['validation']['loss'],test_loss=r['test']['loss'],ood_loss=None if r['ood'] is None else r['ood']['loss'],seconds=r['train_seconds'],clip_fraction=r['clip_fraction'],initial_query_grad=r['initial_diagnostic']['query_grad_norm'],initial_parameter_grad=r['initial_diagnostic']['parameter_grad_norm'],param_grad_cos=r['initial_diagnostic']['param_grad_cos_to_exact'],initial_hash=r['initial_hash'],train_stream_sha256=r['train_stream_sha256'],weights_sha256=r['weight_sha256']))
with (ROOT/'all_runs.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
panels=collections.defaultdict(list)
for r in rows:panels[r['task'],r['seed']].append(r)
for k,rs in panels.items():
    assert len(set(r['initial_hash'] for r in rs))==1
    assert len(set(r['train_stream_sha256'] for r in rs))==1
    assert len(set(r['parameters'] for r in rs))==1
    assert all(r['steps']==1500 for r in rs)
complete={k:v for k,v in panels.items() if len(v)==8}
def lookup(rs,route,resid,mode):
    return next(r for r in rs if r['route']==route and r['residual']==resid and r['mode']==mode)
contrasts=[]
for (task,seed),rs in sorted(complete.items()):
    for metric in (['test_pct'] if task=='memory' else ['test_pct','ood_pct']):
        def v(route,resid,mode):return lookup(rs,route,resid,mode)[metric]
        for route in ['serial','parallel']:
            for m in ['identity','gain2']:
                contrasts.append(dict(task=task,seed=seed,metric=metric,contrast='remove_residual',route=route,mode=m,residual=None,delta_pp=v(route,False,m)-v(route,True,m)))
        for resid in [False,True]:
            for m in ['identity','gain2']:
                contrasts.append(dict(task=task,seed=seed,metric=metric,contrast='parallel_minus_serial',route=None,mode=m,residual=resid,delta_pp=v('parallel',resid,m)-v('serial',resid,m)))
            for route in ['serial','parallel']:
                contrasts.append(dict(task=task,seed=seed,metric=metric,contrast='gain2_minus_identity',route=route,mode=None,residual=resid,delta_pp=v(route,resid,'gain2')-v(route,resid,'identity')))
with (ROOT/'paired_contrasts.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(contrasts[0]));w.writeheader();w.writerows(contrasts)
audit=dict(planned=len(protocol['jobs']),completed=len(rows),complete_panels=[list(x) for x in sorted(complete)],paired_initial_hash=True,paired_training_stream=True,paired_parameter_count=True,recomputed_test_correct=True,recomputed_weight_hash=True,source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['matched_factorial.py','gaf_pilot.py','route_model.py','train_routes.py','base/experiment.py','base/addition_run.py']})
(ROOT/'audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
