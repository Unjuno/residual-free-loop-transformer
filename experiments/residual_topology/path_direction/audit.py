"""Audit all locked runs, report paired contrasts, guard transfer, actual resource counts."""
import hashlib,itertools,json,statistics as st,math
from pathlib import Path
import numpy as np,torch
from scipy.stats import t as student
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,path_grid as pg

def main():
    pilot.worker();lock=json.loads(Path('protocol.json').read_text());assert all(pg.sha(k)==v for k,v in lock['sources'].items());lookup={};streams={};recount=0
    for task,seeds in pg.SEEDS.items():
        for s in seeds:
            rng=np.random.default_rng(700000+s);h=hashlib.sha256()
            for k in range(1,pg.STEPS+1):h.update(bytes.fromhex(pilot.digest(pilot.sample(rng,pilot.BATCH,task))))
            streams[task,s]=h.hexdigest()
    with sdpa_kernel(SDPBackend.MATH):
        for task,s,m in lock['jobs']:
            p=Path('runs')/f'{task}_{s}_{m}.json';r=json.loads(p.read_text());assert (r['task'],r['seed'],r['mode'])==(task,s,m);assert r['steps']==pg.STEPS and r['failure'] is None and r['params']==51424 and len(r['trace'])==pg.STEPS;assert r['stream']==streams[task,s] and pg.sha(p.with_suffix('.pt'))==r['weights_sha256'];model,n,ps,gr=tf.setup(s);assert pilot.digest(ps)==r['initial'];model.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True))
            for key,seed,ood in [('val',pg.VAL,False)]+([('ood',pg.OOD,True)] if task=='addition' else []):assert r['curve'][-1][key]==pilot.evaluate(model,pilot.sample(np.random.default_rng(seed),512,task,ood));recount+=1
            ev=r['events'];nn=pg.STEPS//pg.PERIOD;assert len(ev)==(nn if m in pg.SCORING else 0);assert len(r['cal_hashes'])==(nn if m in pg.SCORING+('two_mix',) else 0);assert r['extra_forwards']==len(ev)*7;assert r['jvps']==sum(e['jvps'] for e in ev);assert r['bp']==(pg.STEPS if m=='bp' else 0);assert r['local_vjps']==(0 if m=='bp' else 26*pg.STEPS+nn*({'two_mix':26,'three_event':8,'same2':17,'cal2':17}.get(m,0)))
            for k,h in r['cal_hashes']:assert h==pilot.digest(pg.sample(task,s,k,1))
            for e in ev:
                k=e['step'];assert (k-1)%pg.PERIOD==0 and e['cal_sha']==pilot.digest(pg.sample(task,s,k,1)) and e['hold_sha']==pilot.digest(pg.sample(task,s,k,2));ix=int(m.startswith('cal'));assert ix==e['score_index'] and e['accepted']==(e['candidate'][ix]<e['original'][ix]-1e-7);assert e['norm_after']<=e['norm_before']+2e-5 and max(np.diff(e['quad']))<1e-8;assert len(e['coeff'])==e['jvps']==len(e['labels']);assert e['jvps']==(16 if m.endswith('2') else 10)
            lookup[task,s,m]=r
    assert len(lookup)==len(lock['jobs'])==48 and len(list(Path('runs').glob('*.json')))==48
    for task,s in streams:assert len({lookup[task,s,m]['initial'] for m in pg.MODES})==1
    stats=[];contrasts=[];eventstats=[];pct=lambda r,k:100*r['curve'][-1][k][0]/512
    for task,seeds in pg.SEEDS.items():
        metric='ood' if task=='addition' else 'val'
        for m in pg.MODES:
            g=[lookup[task,s,m] for s in seeds];times=[r['seconds'] for r in g];stats.append(dict(task=task,mode=m,seeds=list(seeds),id_counts=[r['curve'][-1]['val'][0] for r in g],id_mean=st.mean(pct(r,'val') for r in g),ood_counts=[r['curve'][-1]['ood'][0] for r in g] if task=='addition' else None,ood_mean=st.mean(pct(r,'ood') for r in g) if task=='addition' else None,time_median=st.median(times),time_range=[min(times),max(times)],local_vjps=[r['local_vjps'] for r in g],jvps=[r['jvps'] for r in g],extra_forwards=[r['extra_forwards'] for r in g]))
            ev=[e for r in g for e in r['events']]
            if ev:
                accepted=[e for e in ev if e['accepted']];alt=1-ev[0]['score_index'];d=lambda e,i:e['candidate'][i]-e['original'][i];energy=[sum(x*x for x,q in zip(e['coeff'],e['labels']) if q[1]==1)/max(sum(x*x for x in e['coeff']),1e-30) for e in accepted];eventstats.append(dict(task=task,mode=m,n=len(ev),accepted=len(accepted),hold_improved=sum(d(e,2)<0 for e in accepted),hold_worsened=sum(d(e,2)>0 for e in accepted),hold_equal=sum(d(e,2)==0 for e in accepted),alt_improved=sum(d(e,alt)<0 for e in accepted),alt_worsened=sum(d(e,alt)>0 for e in accepted),hold_mean_retained=st.mean(d(e,2) if e['accepted'] else 0 for e in ev),hold_median_accepted=st.median(d(e,2) for e in accepted) if accepted else None,added_energy_median=st.median(energy) if energy else None))
        pairs=[(m,'bp') for m in pg.MODES if m!='bp']+[(m,'two') for m in pg.MODES if m not in ('bp','two')]+[('cal1','same1'),('cal2','same2'),('same2','same1'),('cal2','cal1'),('cal2','two_mix'),('cal2','three_event')]
        for m,ref in pairs:
            d=[pct(lookup[task,s,m],metric)-pct(lookup[task,s,ref],metric) for s in seeds];mean=st.mean(d);half=float(student.ppf(.975,len(d)-1))*st.stdev(d)/math.sqrt(len(d));contrasts.append(dict(task=task,mode=m,ref=ref,mean_pp=mean,per_seed_pp=d,t95=[mean-half,mean+half],wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),losses=sum(x<0 for x in d)))
    audit=dict(completed=len(lookup),updates=sum(r['steps'] for r in lookup.values()),weights_verified=len(lookup),streams_verified=len(streams),metrics_recomputed=recount,events=sum(len(r['events']) for r in lookup.values()),accepted=sum(e['accepted'] for r in lookup.values() for e in r['events']),cal_batches_verified=sum(len(r['cal_hashes']) for r in lookup.values()),local_vjps=sum(r['local_vjps'] for r in lookup.values()),bp=sum(r['bp'] for r in lookup.values()),jvps=sum(r['jvps'] for r in lookup.values()),extra_forwards=sum(r['extra_forwards'] for r in lookup.values()),test_evaluated=0,preflight_cases=len(json.loads(Path('preflight.json').read_text())))
    out=dict(audit=audit,stats=stats,contrasts=contrasts,eventstats=eventstats);Path('summary.json').write_text(json.dumps(out,indent=2)+'\n')
    with open('counts.tsv','w') as f:
        f.write('task\tmode\tseeds\tid_correct_512\tood_correct_512\tmedian_seconds\tmin_seconds\tmax_seconds\tlocal_vjps\tjvps\textra_forwards\n')
        for q in stats:f.write('\t'.join([q['task'],q['mode'],','.join(map(str,q['seeds'])),','.join(map(str,q['id_counts'])),','.join(map(str,q['ood_counts'])) if q['ood_counts'] else '-',*[format(x,'.9g') for x in (q['time_median'],*q['time_range'])],*[','.join(map(str,q[k])) for k in ('local_vjps','jvps','extra_forwards')]])+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
