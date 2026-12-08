"""Audit the separate raw-gradient followup and compare with locked discovery controls."""
import json,statistics as st,math
from pathlib import Path
import numpy as np,torch
from scipy.stats import t as student
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,path_grid as pg,raw_grid as rg

def main():
    pilot.worker();root=Path('raw_followup');lock=json.loads((root/'protocol.json').read_text());assert all(pg.sha(k)==v for k,v in lock['sources'].items());assert lock['base_protocol_sha256']==pg.sha('protocol.json') and lock['basis_screen_sha256']==pg.sha('basis_screen.json');lookup={};metrics=0
    with sdpa_kernel(SDPBackend.MATH):
        for task,s,m in lock['jobs']:
            p=root/'runs'/f'{task}_{s}_{m}.json';r=json.loads(p.read_text());assert (r['task'],r['seed'],r['mode'])==(task,s,m) and r['steps']==pg.STEPS and r['failure'] is None and r['params']==51424 and pg.sha(p.with_suffix('.pt'))==r['weights_sha256'];ref=json.loads((Path('runs')/f'{task}_{s}_two.json').read_text());assert r['initial']==ref['initial'] and r['stream']==ref['stream'];model,n,ps,gr=tf.setup(s);assert pilot.digest(ps)==r['initial'];model.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True))
            for key,seed,ood in [('val',pg.VAL,False),('ood',pg.OOD,True)]:assert r['curve'][-1][key]==pilot.evaluate(model,pilot.sample(np.random.default_rng(seed),512,task,ood));metrics+=1
            ev=r['events'];assert len(ev)==len(r['cal_hashes'])==60 and r['extra_forwards']==420 and r['local_vjps']==46800 and r['bp']==0 and r['jvps']==960
            for k,h in r['cal_hashes']:assert h==pilot.digest(pg.sample(task,s,k,1))
            for e in ev:
                k=e['step'];assert e['cal_sha']==pilot.digest(pg.sample(task,s,k,1)) and e['hold_sha']==pilot.digest(pg.sample(task,s,k,2));ix=int(m.startswith('cal'));assert ix==e['score_index'] and e['accepted']==(e['candidate'][ix]<e['original'][ix]-1e-7);assert e['norm_after']<=e['norm_before']+2e-5 and e['jvps']==16 and max(np.diff(e['quad']))<1e-8
            lookup[s,m]=r
    assert len(lookup)==len(lock['jobs'])==8;stats=[];contrasts=[];events=[];pct=lambda r,k:100*r['curve'][-1][k][0]/512
    for m in rg.MODES:
        g=[lookup[s,m] for s in rg.SEEDS];times=[r['seconds'] for r in g];stats.append(dict(mode=m,id_counts=[r['curve'][-1]['val'][0] for r in g],id_mean=st.mean(pct(r,'val') for r in g),ood_counts=[r['curve'][-1]['ood'][0] for r in g],ood_mean=st.mean(pct(r,'ood') for r in g),time_median=st.median(times),time_range=[min(times),max(times)]));ev=[e for r in g for e in r['events']];accepted=[e for e in ev if e['accepted']];d=lambda e:e['candidate'][2]-e['original'][2];energy=[sum(x*x for x,q in zip(e['coeff'],e['labels']) if q[1]==1)/max(sum(x*x for x in e['coeff']),1e-30) for e in accepted];events.append(dict(mode=m,n=len(ev),accepted=len(accepted),hold_improved=sum(d(e)<0 for e in accepted),hold_worsened=sum(d(e)>0 for e in accepted),hold_equal=sum(d(e)==0 for e in accepted),hold_mean_retained=st.mean(d(e) if e['accepted'] else 0 for e in ev),added_energy_median=st.median(energy) if energy else None))
        for ref in ('bp','two','two_mix','three_event','same1','cal1','same2','cal2'):
            d=[pct(lookup[s,m],'ood')-pct(json.loads(Path(f'runs/addition_{s}_{ref}.json').read_text()),'ood') for s in rg.SEEDS];mean=st.mean(d);half=float(student.ppf(.975,len(d)-1))*st.stdev(d)/math.sqrt(len(d));contrasts.append(dict(mode=m,ref=ref,mean_pp=mean,per_seed_pp=d,t95=[mean-half,mean+half],wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),losses=sum(x<0 for x in d)))
    audit=dict(completed=len(lookup),updates=sum(r['steps'] for r in lookup.values()),weights_verified=len(lookup),streams_matched_to_audited_two=len(lookup),metrics_recomputed=metrics,events=sum(len(r['events']) for r in lookup.values()),accepted=sum(e['accepted'] for r in lookup.values() for e in r['events']),local_vjps=sum(r['local_vjps'] for r in lookup.values()),jvps=sum(r['jvps'] for r in lookup.values()),extra_forwards=sum(r['extra_forwards'] for r in lookup.values()),test_evaluated=0,preflight_cases=len(json.loads((root/'preflight.json').read_text())))
    out=dict(audit=audit,stats=stats,contrasts=contrasts,eventstats=events);Path('raw_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
