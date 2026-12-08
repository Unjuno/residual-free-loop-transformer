"""Recompute every final validation metric, retained data stream and selection audit."""
import hashlib,itertools,json,statistics as st,math
from pathlib import Path
import numpy as np,torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,reuse as r

def main():
    pilot.worker();lock=json.loads(Path('protocol.json').read_text());assert all(tf.sha(k)==v for k,v in lock['source_sha256'].items()) and tf.sha('fitted.json')==lock['fit_sha256'];f=json.loads(Path('fitted.json').read_text());fit=r.fit();assert f['gains']==fit['gains'] and f['inputs']==fit['inputs'];lookup={};streams={};recount=0;rejected=0
    for t,s in itertools.product(pilot.TASKS,r.SEEDS):
        h=hashlib.sha256();rng=np.random.default_rng(700000+s)
        for _ in range(r.STEPS):h.update(bytes.fromhex(pilot.digest(pilot.sample(rng,pilot.BATCH,t))))
        streams[t,s]=h.hexdigest()
    with sdpa_kernel(SDPBackend.MATH):
        for t,s,m in lock['jobs']:
            p=Path('runs')/f'{t}_{s}_{m}.json';q=json.loads(p.read_text());assert (q['task'],q['seed'],q['mode'])==(t,s,m);assert q['steps']==r.STEPS and q['failure'] is None and q['params']==51424 and q['stream']==streams[t,s];assert tf.sha(p.with_suffix('.pt'))==q['weights_sha256'];model,n,ps,gr=tf.setup(s);assert pilot.digest(ps)==q['initial'];model.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True));assert q['curve'][-1]['val']==pilot.evaluate(model,pilot.sample(np.random.default_rng(r.VAL),512,t));recount+=1
            if t=='addition':assert q['curve'][-1]['ood']==pilot.evaluate(model,pilot.sample(np.random.default_rng(r.OOD),512,t,True));recount+=1
            ev=q['events'];expected=0 if m in ('bp','two') else 18 if m=='teacher' else 90;assert len(ev)==expected and q['extra_forwards']==2*expected and q['jvps']==sum(e['jvps'] for e in ev);assert q['local_vjps']==(0 if m=='bp' else 26*r.STEPS);assert q['bp']==(r.STEPS if m=='bp' else 0)
            for e in ev:
                assert e['accepted']==(e['candidate_loss']<e['base_loss']-1e-7);assert e['actual_loss']==(e['candidate_loss'] if e['accepted'] else e['base_loss']);assert e['norm_after']<=e['norm_before']+2e-5;rejected+=int(not e['accepted'])
                if e['teacher']:assert e['jvps']==10 and max(np.diff(e['quadratic']))<1e-8
                else:assert e['jvps']==0
            lookup[t,s,m]=q
    for t,s in streams:assert len({lookup[t,s,m]['initial'] for m in r.MODES})==1
    stats=[];contrasts=[];phase=[]
    for t,m in itertools.product(pilot.TASKS,r.MODES):
        g=[lookup[t,s,m] for s in r.SEEDS];metric='val' if t=='memory' else 'ood';pct=lambda q,k:100*q['curve'][-1][k][0]/512;ev=[e for q in g for e in q['events']];te=[e for e in ev if e['teacher']];other=[e for e in ev if not e['teacher']];times=[q['seconds'] for q in g];stats.append(dict(task=t,mode=m,id_correct=[q['curve'][-1]['val'][0] for q in g],ood_correct=[q['curve'][-1]['ood'][0] for q in g] if t=='addition' else None,id_mean=st.mean(pct(q,'val') for q in g),ood_mean=st.mean(pct(q,'ood') for q in g) if t=='addition' else None,time_median=st.median(times),time_range=[min(times),max(times)],teachers=len(te),teacher_accepted=sum(e['accepted'] for e in te),cached=len(other),cached_accepted=sum(e['accepted'] for e in other),jvps_per_run=g[0]['jvps'],extra_forwards_per_run=g[0]['extra_forwards']))
        for ref in ('bp','two','teacher','permuted'):
            ds=[pct(lookup[t,s,m],metric)-pct(lookup[t,s,ref],metric) for s in r.SEEDS];mean=st.mean(ds);half=4.3026527299*st.stdev(ds)/math.sqrt(3);contrasts.append(dict(task=t,mode=m,ref=ref,per_seed_pp=ds,mean_pp=mean,unadjusted_t95=[mean-half,mean+half],wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds),losses=sum(d<0 for d in ds)))
        for i in range(6):
            ee=[e for e in other if (e['step']-1)//r.PHASE==i]
            if ee:phase.append(dict(task=t,mode=m,phase=i,n=len(ee),accepted=sum(e['accepted'] for e in ee)))
    out=dict(audit=dict(completed=len(lookup),updates=sum(q['steps'] for q in lookup.values()),weights_verified=len(lookup),streams_verified=len(streams),metrics_recomputed=recount,events=sum(len(q['events']) for q in lookup.values()),rejected=rejected,local_vjps=sum(q['local_vjps'] for q in lookup.values()),bp=sum(q['bp'] for q in lookup.values()),jvps=sum(q['jvps'] for q in lookup.values()),extra_forwards=sum(q['extra_forwards'] for q in lookup.values()),preflight_cases=len(json.loads(Path('preflight.json').read_text())),test_evaluated=0),stats=stats,contrasts=contrasts,phase=phase);Path('summary.json').write_text(json.dumps(out,indent=2)+'\n')
    with open('counts.tsv','w') as fp:
        fp.write('task\tmode\tid_correct_512\tood_correct_512\tmedian_s\tmin_s\tmax_s\tteacher_accept\tteacher_n\tcache_accept\tcache_n\tjvps_per_run\textra_forwards_per_run\n')
        for q in stats:fp.write('\t'.join([q['task'],q['mode'],','.join(map(str,q['id_correct'])),','.join(map(str,q['ood_correct'])) if q['ood_correct'] else '-']+[format(x,'.9g') for x in [q['time_median'],*q['time_range']]]+[str(q[k]) for k in ('teacher_accepted','teachers','cached_accepted','cached','jvps_per_run','extra_forwards_per_run')])+'\n')
    print(json.dumps(out['audit'],indent=2));print(Path('counts.tsv').read_text());print(json.dumps([q for q in contrasts if q['mode'] in ('reuse','offline') and q['ref'] in ('two','bp','permuted')],indent=2))
if __name__=='__main__':main()
