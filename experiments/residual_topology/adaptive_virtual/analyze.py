"""Audit and aggregate all fixed jobs. No Test generation; no candidate selection from Validation."""
import csv,itertools,json,statistics as st
from pathlib import Path
import numpy as np,torch
import pilot,adaptive as a

def checkpoint(r,step):return next(x for x in r['curve'] if x['step']==step)
def pct(c,k):return None if c[k] is None else 100*c[k][0]/c[k][1]
def ci(d):
    d=np.array(d);m=float(d.mean());h=3.182446305284263*float(d.std(ddof=1))/len(d)**.5
    return dict(mean=m,ci95_unadjusted=[m-h,m+h],differences=d.tolist(),positive=int((d>0).sum()),zero=int((d==0).sum()),negative=int((d<0).sum()))
def main():
    pilot.worker();lock=json.loads(Path('protocol.json').read_text());assert a.sha('adaptive.py')==lock['source_sha256'] and a.sha('pilot.py')==lock['pilot_sha256']
    rows=[];state_digests={};deploy=0;verified=0
    for t,s,m in lock['jobs']:
        p=Path('runs')/f'{t}_{s}_{m}.json';r=json.loads(p.read_text());assert (r['task'],r['seed'],r['mode'])==(t,s,m) and r['failure'] is None and r['steps']==(a.BASE if m=='base' else a.STEPS) and r['params']==51424
        assert r['weights_sha256']==a.sha(p.with_suffix('.pt'));verified+=1
        if m=='base':assert r['extended_sha256']==a.sha(p.with_name(p.stem+'_extended.pt'));verified+=1
        torch.manual_seed(s);model=a.Model(t);assert pilot.digest(model.parameters())==r['initial'];w=torch.load(p.with_suffix('.pt'),weights_only=True);model.load_state_dict(w);ref=pilot.Model('A',t=='memory','native');ref.load_state_dict(w);b=a.probe(t,s,9999,3)
        with torch.no_grad():assert torch.equal(model(b),ref(b))
        deploy+=1;state_digests[t,s,m]=pilot.digest(model.parameters());rows.append(r)
    lookup={(r['task'],r['seed'],r['mode']):r for r in rows};assert len(rows)==40
    for t,s in itertools.product(a.TASKS,a.SEEDS):
        g=[lookup[t,s,m] for m in a.MODES];assert len({(r['initial'],r['stream1500'],r['params']) for r in g})==1
        x,y=lookup[t,s,'random'],lookup[t,s,'random_matched'];assert [(r['step'],r['chosen'],r['pool']) for r in x['events']]==[(r['step'],r['chosen'],r['pool']) for r in y['events']]
        assert all(r['commit_equal'] for m in ('select','random_matched') for r in lookup[t,s,m]['events'])
    stats=[];contrasts={};events=[];time_pairs=[];curves=[]
    for t,m in itertools.product(a.TASKS,a.MODES):
        g=[lookup[t,s,m] for s in a.SEEDS];v=[checkpoint(r,a.STEPS) for r in g];ev=[e for r in g for e in r['events']];sc=[e for e in ev if 'scores' in e];tim=[c['seconds'] for c in v];
        stats.append(dict(task=t,mode=m,val_correct=[c['val'][0] for c in v],ood_correct=[c['ood'][0] for c in v] if t=='addition' else None,val_mean=st.mean(pct(c,'val') for c in v),ood_mean=st.mean(pct(c,'ood') for c in v) if t=='addition' else None,time_median=st.median(tim),time_range=[min(tim),max(tim)],bp=v[0]['bp'],shadow=v[0]['shadow'],scoring=v[0]['scoring'],success95=sum(pct(c,'val')>=95 for c in v),first95=[next((c['step'] for c in r['curve'] if c['step']<=a.STEPS and pct(c,'val')>=95),None) for r in g],base_extended_val_mean=st.mean(pct(r['curve'][-1],'val') for r in g) if m=='base' else None,base_extended_ood_mean=st.mean(pct(r['curve'][-1],'ood') for r in g) if m=='base' and t=='addition' else None,search_median=st.median(r['search_seconds'] for r in g)))
        if sc:events.append(dict(task=t,mode=m,n=len(sc),hold_improved=sum(e['hold_delta']<0 for e in sc),hold_tie=sum(e['hold_delta']==0 for e in sc),hold_worse=sum(e['hold_delta']>0 for e in sc),hold_median=st.median(e['hold_delta'] for e in sc),cal_improved=sum(e['cal_delta']<0 for e in sc),cal_median=st.median(e['cal_delta'] for e in sc),chosen_counts=[sum(e['chosen']==k for e in sc) for k in range(6)],nonzero_chosen=sum(e['chosen']!=0 for e in sc)))
        for k in range(100,a.STEPS+1,100):
            cv=[checkpoint(r,k) for r in g];curves.append(dict(task=t,mode=m,step=k,val_mean=st.mean(pct(c,'val') for c in cv),ood_mean=st.mean(pct(c,'ood') for c in cv) if t=='addition' else None,seconds_median=st.median(c['seconds'] for c in cv)))
    for t in a.TASKS:
        metric='val' if t=='memory' else 'ood'
        for m in ('base','fixed','random','random_matched'):
            contrasts[t+' select-'+m]=ci([pct(checkpoint(lookup[t,s,'select'],a.STEPS),metric)-pct(checkpoint(lookup[t,s,m],a.STEPS),metric) for s in a.SEEDS])
        for s in a.SEEDS:
            se=checkpoint(lookup[t,s,'select'],a.STEPS);base=lookup[t,s,'base'];bs=[c for c in base['curve'] if c['seconds']<=se['seconds']];b=bs[-1] if bs else None
            time_pairs.append(dict(task=t,seed=s,select_seconds=se['seconds'],select_accuracy=pct(se,metric),base_step=b['step'] if b else None,base_seconds=b['seconds'] if b else None,base_accuracy=pct(b,metric) if b else None,base_extended_seconds=base['curve'][-1]['seconds'],base_at1600_accuracy=pct(checkpoint(base,1600),metric)))
    audit=dict(completed=len(rows),updates=sum(r['steps'] for r in rows),verified_checkpoint_hashes=verified,paired_init_stream_params=True,preflight=len(json.loads(Path('preflight.json').read_text())),simulated_commit_equal=sum(e.get('commit_equal',False) for r in rows for e in r['events']),virtual_optimizer_steps=sum(checkpoint(r,a.STEPS)['shadow'] for r in rows),actual_bp_calls=sum(r['curve'][-1]['bp'] for r in rows),scoring_forward_calls=sum(checkpoint(r,a.STEPS)['scoring'] for r in rows),deploy_equal=deploy,random_matched_weight_equal=sum(state_digests[t,s,'random']==state_digests[t,s,'random_matched'] for t,s in itertools.product(a.TASKS,a.SEEDS)),test_evaluated=0,nonfinite_failures=0)
    out=dict(audit=audit,stats=stats,contrasts=contrasts,events=events,time_pairs=time_pairs,curves=curves)
    Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with open('counts.tsv','w') as f:
        f.write('task\tmode\tseeds\tval_correct_512\tood_correct_512\tmedian_seconds\tmin_seconds\tmax_seconds\tbp_calls\tshadow_steps\tscoring_forwards\n')
        for r in stats:f.write('\t'.join([r['task'],r['mode'],','.join(map(str,a.SEEDS)),','.join(map(str,r['val_correct'])),','.join(map(str,r['ood_correct'])) if r['ood_correct'] else '-']+[format(r['time_median'],'.9g'),*[format(x,'.9g') for x in r['time_range']],str(r['bp']),str(r['shadow']),str(r['scoring'])])+'\n')
    print(json.dumps({k:out[k] for k in ('audit','stats','contrasts','events','time_pairs')},indent=2))
if __name__=='__main__':main()
