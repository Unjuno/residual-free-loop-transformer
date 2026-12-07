"""Audit cheap followup and compare to the same discovery base seeds (not independent)."""
import hashlib,itertools,json,statistics as st
from pathlib import Path
import numpy as np,torch
import pilot,adaptive as a,halving as h,cheap

def main():
    pilot.worker();lock=json.loads(Path('cheap_protocol.json').read_text());assert lock['base_protocol_sha256']==a.sha('protocol.json') and all(a.sha(k)==v for k,v in lock['sources'].items());rows=[];recomputed=0;no_event=0
    for t,s,m in lock['jobs']:
        p=Path('cheap_runs')/f'{t}_{s}_{m}.json';r=json.loads(p.read_text());assert (t,s,m)==(r['task'],r['seed'],r['mode']) and r['failure'] is None and r['budget']==r['progress']==h.BUDGET and r['params']==51424 and r['deploy_equal'];assert a.sha(p.with_suffix('.pt'))==r['weights_sha256']
        base=Path('runs')/f'{t}_{s}_base.json';b=json.loads(base.read_text());assert b['initial']==r['initial'];rng=np.random.default_rng(700000+s);chain=hashlib.sha256();events={e['progress']:e for e in r['events']}
        for k in range(1,h.BUDGET+1):
            if k-1 in events and events[k-1]['reseed'] is not None:rng=np.random.default_rng(np.random.SeedSequence(events[k-1]['reseed']))
            chain.update(bytes.fromhex(pilot.digest(pilot.sample(rng,pilot.BATCH,t))))
        assert chain.hexdigest()==r['stream']
        torch.manual_seed(s);model=a.Model(t);assert pilot.digest(model.parameters())==r['initial'];model.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True))
        if not events:
            old=torch.load(base.with_suffix('.pt'),weights_only=True);assert all(torch.equal(v,old[n]) for n,v in model.state_dict().items());no_event+=1
        for name,seed,ood in [('val',h.VAL,False)]+([('ood',h.OOD,True)] if t=='addition' else []):
            assert pilot.evaluate(model,pilot.sample(np.random.default_rng(seed),512,t,ood))==r['curve'][-1][name];recomputed+=1
        r['base']=b;rows.append(r)
    assert len(rows)==24
    stats=[];pct=lambda r,k:100*r['curve'][-1][k][0]/512
    for t,m in itertools.product(h.TASKS,cheap.MODES):
        g=sorted([r for r in rows if (r['task'],r['mode'])==(t,m)],key=lambda r:r['seed']);metric='val' if t=='memory' else 'ood';ds=[pct(r,metric)-pct(r['base'],metric) for r in g];mean=st.mean(ds);half=3.182446305284263*st.stdev(ds)/2;times=[r['seconds'] for r in g]
        stats.append(dict(task=t,mode=m,id_correct=[r['curve'][-1]['val'][0] for r in g],ood_correct=[r['curve'][-1]['ood'][0] for r in g] if t=='addition' else None,id_mean=st.mean(pct(r,'val') for r in g),ood_mean=st.mean(pct(r,'ood') for r in g) if t=='addition' else None,success95=sum(pct(r,'val')>=95 for r in g),event_counts=[len(r['events']) for r in g],mean_delta_pp=mean,per_seed_pp=ds,unadjusted_t95=[mean-half,mean+half],wins=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),losses=sum(x<0 for x in ds),time_median=st.median(times),time_range=[min(times),max(times)]))
    audit=dict(completed=len(rows),total_update_calls=sum(r['budget'] for r in rows),retained_updates=sum(r['progress'] for r in rows),discarded_updates=0,verified_weight_hashes=len(rows),recomputed_retained_streams=len(rows),recomputed_validation_metrics=recomputed,matched_no_event_weight_equal=no_event,deploy_equal=len(rows),nonfinite_failures=0,test_evaluated=0,independent_confirmation=False)
    out=dict(audit=audit,stats=stats);Path('cheap_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    with open('cheap_counts.tsv','w') as f:
        f.write('task\tmode\tseeds\tid_correct_512\tood_correct_512\tevents\tmedian_seconds\tmin_seconds\tmax_seconds\n')
        for r in stats:f.write('\t'.join([r['task'],r['mode'],','.join(map(str,h.SEEDS)),','.join(map(str,r['id_correct'])),','.join(map(str,r['ood_correct'])) if r['ood_correct'] else '-',','.join(map(str,r['event_counts'])),format(r['time_median'],'.9g'),*[format(x,'.9g') for x in r['time_range']]])+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
