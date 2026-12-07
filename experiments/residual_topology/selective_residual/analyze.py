"""Verify checkpoint/data hashes, final metrics and counterfactual memory behavior."""
import hashlib,itertools,json,statistics as st,math,csv
from pathlib import Path
import numpy as np,torch
import pilot,selective as s
from orth_control import OrthModel
MODES=s.MODES+('orth_only',); PROBE=2026121612
@torch.no_grad()
def predict(m,b):return torch.cat([m(tuple(x[i:i+64] for x in b)).argmax(-1) for i in range(0,len(b[-1]),64)])
def counterfactual(m):
    b=pilot.sample(np.random.default_rng(PROBE),512,'memory');src,dst,start,bits,target=b;ind=torch.arange(len(start));q=(src==start[:,None]).long().argmax(1);a=(q+1)%16;bb=(q+2)%16
    rel=dst.clone();rel[ind,q]=dst[ind,a];rel[ind,a]=dst[ind,q];newtarget=rel[ind,q];assert (target!=newtarget).all()
    irr=dst.clone();irr[ind,a]=dst[ind,bb];irr[ind,bb]=dst[ind,a];assert torch.equal(irr[ind,q],target)
    p=predict(m,b);pr=predict(m,(src,rel,start,bits,newtarget));pi=predict(m,(src,irr,start,bits,target))
    return dict(n=len(p),orig_correct=int((p==target).sum()),relevant_both_correct=int(((p==target)&(pr==newtarget)).sum()),relevant_prediction_changed=int((p!=pr).sum()),irrelevant_both_correct=int(((p==target)&(pi==target)).sum()),irrelevant_prediction_unchanged=int((p==pi).sum()),original_pred=p.tolist(),relevant_pred=pr.tolist(),irrelevant_pred=pi.tolist(),target=target.tolist(),newtarget=newtarget.tolist())
def main():
    pilot.worker();locks=[json.loads(Path(p).read_text()) for p in ('protocol.json','orth_protocol.json')];assert all(s.sha(k)==v for l in locks for k,v in l['source_sha256'].items());jobs=[tuple(j) for l in locks for j in l['jobs']];assert len(set(jobs))==66;rows=[];diag=[];recomputed=0;streams={}
    for t,seed in itertools.product(s.TASKS,s.SEEDS):
        rng=np.random.default_rng(700000+seed);h=hashlib.sha256()
        for _ in range(s.STEPS):h.update(bytes.fromhex(pilot.digest(pilot.sample(rng,pilot.BATCH,t))))
        streams[t,seed]=h.hexdigest()
    for t,seed,mode in jobs:
        p=Path('runs')/f'{t}_{seed}_{mode}.json';r=json.loads(p.read_text());assert (r['task'],r['seed'],r['mode'])==(t,seed,mode);assert r['failure'] is None and r['steps']==s.STEPS and r['params']==51424;assert s.sha(p.with_suffix('.pt'))==r['weights_sha256'];assert r['stream']==streams[t,seed]
        torch.manual_seed(seed);m=OrthModel(mode) if mode=='orth_only' else s.Model(mode);assert pilot.digest(m.parameters())==r['initial'];m.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True));m.progress=r['progress']
        for key,vseed,ood in [('val',s.VAL,False)]+([('ood',s.OOD,True)] if t=='addition' else []):
            v=pilot.evaluate(m,pilot.sample(np.random.default_rng(vseed),512,t,ood));assert v==r['curve'][-1][key],(t,seed,mode,v,r['curve'][-1][key]);recomputed+=1
        if t=='memory':diag.append(dict(seed=seed,mode=mode,**counterfactual(m)))
        rows.append(r)
    for t,seed in itertools.product(s.TASKS,s.SEEDS):assert len({(r['initial'],r['stream'],r['params']) for r in rows if (r['task'],r['seed'])==(t,seed)})==1
    stats=[];pct=lambda r,k:100*r['curve'][-1][k][0]/512
    for t,mode in itertools.product(s.TASKS,MODES):
        g=sorted([r for r in rows if (r['task'],r['mode'])==(t,mode)],key=lambda r:r['seed']);assert len(g)==3;metric='val' if t=='memory' else 'ood';ref=sorted([r for r in rows if (r['task'],r['mode'])==(t,'standard')],key=lambda r:r['seed']);d=[pct(r,metric)-pct(q,metric) for r,q in zip(g,ref)];mean=st.mean(d);half=4.3026527299*st.stdev(d)/math.sqrt(3);times=[r['seconds'] for r in g]
        stats.append(dict(task=t,mode=mode,id_counts=[r['curve'][-1]['val'][0] for r in g],id_mean=st.mean(pct(r,'val') for r in g),ood_counts=[r['curve'][-1]['ood'][0] for r in g] if t=='addition' else None,ood_mean=st.mean(pct(r,'ood') for r in g) if t=='addition' else None,delta_vs_standard=d,mean_delta=mean,unadjusted_t95=[mean-half,mean+half],success95=sum(pct(r,'val')>=95 for r in g),first95=[next((q['step'] for q in r['curve'] if q['val'][0]/512>=.95),None) for r in g],time_median=st.median(times),time_range=[min(times),max(times)]))
    dg=[dict(mode=m,**{k:st.mean(100*r[k]/512 for r in diag if r['mode']==m) for k in ('orig_correct','relevant_both_correct','relevant_prediction_changed','irrelevant_both_correct','irrelevant_prediction_unchanged')}) for m in MODES]
    audit=dict(completed=len(rows),updates=sum(r['steps'] for r in rows),verified_checkpoint_hashes=len(rows),recomputed_streams=len(streams),recomputed_validation_metrics=recomputed,paired_initial_data_params=True,counterfactual_models=len(diag),test_evaluated=0,nonfinite_failures=0)
    out=dict(audit=audit,stats=stats,counterfactual_summary=dg);Path('summary.json').write_text(json.dumps(out,indent=2)+'\n');Path('counterfactual.json').write_text(json.dumps(diag,separators=(',',':'))+'\n')
    with open('counts.tsv','w') as f:
        f.write('task\tmode\tseeds\tid_correct_512\tood_correct_512\n')
        for r in stats:f.write('\t'.join([r['task'],r['mode'],','.join(map(str,s.SEEDS)),','.join(map(str,r['id_counts'])),','.join(map(str,r['ood_counts'])) if r['ood_counts'] else '-'])+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
