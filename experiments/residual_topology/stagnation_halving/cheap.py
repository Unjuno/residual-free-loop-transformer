"""Posthoc followup: cheap plateau-triggered interventions, same discovery seeds, equal budget."""
import hashlib,itertools,json,multiprocessing as mp,time
from pathlib import Path
import numpy as np,torch
import pilot,adaptive as a,halving as h
MODES=('cheap_data','cheap_joint','moment_reset')

def run(job):
    t,s,mode=job;path=Path('cheap_runs')/f'{t}_{s}_{mode}.json';assert not path.exists();m,o=h.make(t,s,.001);init=pilot.digest(m.parameters());rng=np.random.default_rng(700000+s);chain=hashlib.sha256();mon=pilot.sample(np.random.default_rng(h.MON),128,t);val=pilot.sample(np.random.default_rng(h.VAL),512,t);ood=pilot.sample(np.random.default_rng(h.OOD),512,t,True) if t=='addition' else None
    events=[];checks=[];curve=[];last=None;sec=0.;clips=0;c=None;until=0;wall=time.perf_counter();failure=None;done=0
    try:
        for k in range(1,h.BUDGET+1):
            p=k-1;st=time.perf_counter()
            if p>=until:c=None
            if p and p%h.CHECK==0:
                v=pilot.evaluate(m,mon);improve=None if last is None else (last[2]-v[2])/max(last[2],1e-12);last=v
                gate=bool(p>=h.FIRST and improve is not None and improve<h.THRESHOLD and v[0]/v[1]<h.TARGET)
                checks.append(dict(progress=p,monitor=v,relative_improvement=improve,trigger=gate))
                if gate:
                    r=np.random.default_rng(np.random.SeedSequence([s,p,37191]));j=None;rs=None
                    if mode=='cheap_data':
                        j=int(r.integers(1,6));rs=[s,p,9221,j];rng=np.random.default_rng(np.random.SeedSequence(rs))
                    elif mode=='cheap_joint':
                        seeded,_=a.candidates(s,p+1);pool=[(None,None),(a.FIXED,None),(seeded[2],None),(seeded[4],None),(None,[s,p,9221,4]),(None,[s,p,9221,5])];j=int(r.integers(6));c,rs=pool[j];until=p+50
                        if rs is not None:rng=np.random.default_rng(np.random.SeedSequence(rs))
                    else:
                        old=pilot.digest(m.parameters());o=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False);assert pilot.digest(m.parameters())==old and len(o.state)==0
                    events.append(dict(progress=p,chosen=j,reseed=rs,edge=c,edge_until=until,optimizer_reset=mode=='moment_reset'))
            _,cl=h.train_step(t,m,o,rng,chain,k,c,.001);clips+=cl;done=k;sec+=time.perf_counter()-st
            if k%300==0:curve.append(dict(budget=k,progress=k,seconds=sec,val=pilot.evaluate(m,val),ood=pilot.evaluate(m,ood) if ood is not None else None))
    except FloatingPointError as e:failure=str(e)
    if failure is None:
        w=path.with_suffix('.pt');torch.save(m.state_dict(),w);torch.manual_seed(s);ref=pilot.Model('A',t=='memory','native');ref.load_state_dict(m.state_dict());b=h.sample(t,s,0,888,32);assert torch.equal(ref(b),m(b))
    row=dict(task=t,seed=s,mode=mode,budget=done,progress=done,failure=failure,params=sum(p.numel() for p in m.parameters()),initial=init,stream=chain.hexdigest(),seconds=sec,wall_seconds=time.perf_counter()-wall,events=events,checks=checks,curve=curve,clip_retained=clips,weights_sha256=a.sha(w) if failure is None else None,deploy_equal=failure is None)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,allow_nan=False)+'\n');tmp.replace(path);return row

if __name__=='__main__':
    Path('cheap_runs').mkdir(exist_ok=False);jobs=list(itertools.product(h.TASKS,h.SEEDS,MODES));np.random.default_rng(931).shuffle(jobs)
    lock=dict(jobs=jobs,budget=h.BUDGET,base_protocol_sha256=a.sha('protocol.json'),sources={p:a.sha(p) for p in ('pilot.py','adaptive.py','halving.py','cheap.py')},trigger='same monitor and gate as primary; no candidate scoring',modes={'cheap_data':'choose one of five fresh data RNGs uniformly and persist','cheap_joint':'choose one of same six mixed candidates uniformly, backward edge for next50 updates, reseeded RNG persists','moment_reset':'reset AdamW moments and bias-correction counter, preserve weights and current LR schedule'},selection='posthoc exploratory followup after primary results, same seeds/validation; not independent; no Test',workers=4,threads=1)
    Path('cheap_protocol.json').write_text(json.dumps(lock,indent=2)+'\n');start=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['budget'],len(r['events']),r['curve'][-1],r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
