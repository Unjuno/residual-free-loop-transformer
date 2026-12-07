"""Full panel audit, recompute training stream and final validation, aggregate paired results."""
import hashlib,itertools,json,statistics as st,math
from pathlib import Path
import numpy as np,torch
import pilot,adaptive as a,halving as h

def main():
    pilot.worker();p=json.loads(Path('protocol.json').read_text());assert all(a.sha(k)==v for k,v in p['source_sha256'].items());rows=[];recomputed=0
    for t,s,m in p['jobs']:
        path=Path('runs')/f'{t}_{s}_{m}.json';r=json.loads(path.read_text());assert (t,s,m)==(r['task'],r['seed'],r['mode']);assert r['failure'] is None and r['budget']==h.BUDGET and r['params']==51424 and r['deploy_equal'];assert a.sha(path.with_suffix('.pt'))==r['weights_sha256']
        ev={e['progress_before']:e for e in r['events']};assert r['progress']+len(ev)*63==h.BUDGET
        rng=np.random.default_rng(700000+s);chain=hashlib.sha256()
        for k in range(1,r['progress']+1):
            if k-1 in ev:
                e=ev[k-1];rs=e['pool'][e['chosen']][1]
                if rs is not None:rng=np.random.default_rng(np.random.SeedSequence(rs))
                assert e['spent']==113 and e['scoring_calls']==11
                assert [len(q['active']) for q in e['stages']]==[6,3,2] and [len(q['survive']) for q in e['stages']]==[3,2,1]
                assert all(0 in q['survive'] for q in e['stages'][:-1]);assert e['chosen']==e['stages'][-1]['survive'][0]
                if m!='trigger_random':assert e['chosen']==min(e['stages'][-1]['active'],key=lambda j:(e['stages'][-1]['scores'][str(j)][2],j))
            b=pilot.sample(rng,pilot.BATCH,t);chain.update(bytes.fromhex(pilot.digest(b)))
        assert chain.hexdigest()==r['stream']
        torch.manual_seed(s);model=a.Model(t);assert pilot.digest(model.parameters())==r['initial'];model.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True))
        for name,seed,ood in [('val',h.VAL,False)]+([('ood',h.OOD,True)] if t=='addition' else []):
            got=pilot.evaluate(model,pilot.sample(np.random.default_rng(seed),512,t,ood));assert got==r['curve'][-1][name];recomputed+=1
        rows.append(r)
    assert len(rows)==56
    lookup={(r['task'],r['seed'],r['mode']):r for r in rows}
    matched_no_search=0
    for t,s in itertools.product(h.TASKS,h.SEEDS):
        group=[lookup[t,s,m] for m in h.MODES];assert len({(r['initial'],r['params']) for r in group})==1
        assert len({r['stream'] for r in group if r['mode'] in ('base','fixed','lr2')})==1
        for r in group:
            if r['mode'].startswith('trigger') and not r['events']:
                a0=torch.load(Path('runs')/f'{t}_{s}_base.pt',weights_only=True);a1=torch.load(Path('runs')/f'{t}_{s}_{r["mode"]}.pt',weights_only=True);assert all(torch.equal(v,a1[n]) for n,v in a0.items());matched_no_search+=1
    stats=[];contrasts=[];event_stats=[]
    pct=lambda r,k:100*r['curve'][-1][k][0]/r['curve'][-1][k][1]
    for t,m in itertools.product(h.TASKS,h.MODES):
        g=[lookup[t,s,m] for s in h.SEEDS];events=[e for r in g for e in r['events']];times=[r['seconds'] for r in g];metric='val' if t=='memory' else 'ood'
        stats.append(dict(task=t,mode=m,id_correct=[r['curve'][-1]['val'][0] for r in g],ood_correct=[r['curve'][-1]['ood'][0] for r in g] if t=='addition' else None,id_mean=st.mean(pct(r,'val') for r in g),ood_mean=st.mean(pct(r,'ood') for r in g) if t=='addition' else None,success95=sum(pct(r,'val')>=95 for r in g),progress=[r['progress'] for r in g],event_count=[len(r['events']) for r in g],time_median=st.median(times),time_range=[min(times),max(times)],wall_median=st.median(r['wall_seconds'] for r in g)))
        for ref in ('base','trigger_random'):
            d=[pct(lookup[t,s,m],metric)-pct(lookup[t,s,ref],metric) for s in h.SEEDS];mean=st.mean(d);half=3.182446305284263*st.stdev(d)/2
            contrasts.append(dict(task=t,mode=m,ref=ref,mean_pp=mean,per_seed_pp=d,unadjusted_t95=[mean-half,mean+half],wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),losses=sum(x<0 for x in d)))
        if events:
            ds=[e['hold_chosen'][2]-e['hold_base'][2] for e in events];oodd=[100*(e['ood_diagnostic'][1][0]-e['ood_diagnostic'][0][0])/128 for e in events] if t=='addition' else []
            event_stats.append(dict(task=t,mode=m,n=len(events),chosen=[sum(e['chosen']==j for e in events) for j in range(6)],id_loss_wins=sum(x<0 for x in ds),id_loss_ties=sum(x==0 for x in ds),id_loss_losses=sum(x>0 for x in ds),id_loss_mean=st.mean(ds),ood_pp_mean=st.mean(oodd) if oodd else None))
    audit=dict(completed=len(rows),total_update_calls=sum(r['budget'] for r in rows),retained_updates=sum(r['progress'] for r in rows),discarded_updates=sum(r['budget']-r['progress'] for r in rows),search_events=sum(len(r['events']) for r in rows),verified_weight_hashes=len(rows),recomputed_retained_streams=len(rows),recomputed_validation_metrics=recomputed,paired_initial_params=True,matched_no_search_weight_equal=matched_no_search,preflight_cases=len(json.loads(Path('preflight.json').read_text())),deploy_equal=len(rows),nonfinite_failures=0,test_evaluated=0)
    out=dict(audit=audit,stats=stats,contrasts=contrasts,event_stats=event_stats);Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with open('counts.tsv','w') as f:
        f.write('task\tmode\tseeds\tid_correct_512\tood_correct_512\tretained_steps\tsearch_events\tmedian_seconds\tmin_seconds\tmax_seconds\n')
        for r in stats:f.write('\t'.join([r['task'],r['mode'],','.join(map(str,h.SEEDS)),','.join(map(str,r['id_correct'])),','.join(map(str,r['ood_correct'])) if r['ood_correct'] else '-',','.join(map(str,r['progress'])),','.join(map(str,r['event_count'])),format(r['time_median'],'.9g'),*[format(x,'.9g') for x in r['time_range']]])+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
