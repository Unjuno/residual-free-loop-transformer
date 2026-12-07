"""Fixed-checkpoint branching: horizon and train-data reseed, not deployed adaptive training."""
import copy,itertools,json,multiprocessing as mp,time,statistics as st
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from scipy.stats import spearmanr
import pilot,adaptive as a
CHECKPOINTS=(600,1200); HORIZONS=(1,10,25,50,100); N=100

def step(m,opt,b,c,k):
    opt.param_groups[0]['lr']=.001*min(1,k/30);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(b,c),b[-1]);loss.backward();gn=torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.);assert torch.isfinite(loss) and torch.isfinite(gn);opt.step()
def rng_copy(rng):
    r=np.random.default_rng();r.bit_generator.state=copy.deepcopy(rng.bit_generator.state);return r

def branch(t,s,k,m,opt,rng):
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict());old=pilot.digest(m.parameters());pool,idx=a.candidates(s,k+1);pool=list(pool)+[None,None]
    cal=pilot.sample(np.random.default_rng(np.random.SeedSequence([s,k,14171])),64,t);hold=pilot.sample(np.random.default_rng(np.random.SeedSequence([s,k,14172])),256,t)
    ood=pilot.sample(np.random.default_rng(np.random.SeedSequence([s,k,14173])),256,t,True) if t=='addition' else None
    rows=[]
    for j,c in enumerate(pool):
        bm=a.Model(t);bm.load_state_dict(weights);bo=torch.optim.AdamW(bm.parameters(),lr=.001,weight_decay=.01,foreach=False);bo.load_state_dict(copy.deepcopy(optim));assert pilot.digest(bm.parameters())==old and a.equal(a.state(opt,list(m.parameters())),a.state(bo,list(bm.parameters())))
        br=rng_copy(rng) if j<6 else np.random.default_rng(np.random.SeedSequence([s,k,14174,j]));h=__import__('hashlib').sha256();curve=[];start=time.perf_counter()
        for u in range(1,N+1):
            b=pilot.sample(br,pilot.BATCH,t);h.update(bytes.fromhex(pilot.digest(b)));step(bm,bo,b,c,k+u)
            if u in HORIZONS:
                curve.append(dict(horizon=u,cal=pilot.evaluate(bm,cal),hold=pilot.evaluate(bm,hold),ood=pilot.evaluate(bm,ood) if ood is not None else None))
        rows.append(dict(index=j,family='ordinary' if j==0 else ('gradient' if j<6 else 'data_reseed'),candidate=c,data_seed=None if j<6 else [s,k,14174,j],curve=curve,train_stream=h.hexdigest(),seconds=time.perf_counter()-start))
    assert pilot.digest(m.parameters())==old
    assert all(rows[0]['train_stream']==r['train_stream'] for r in rows[:6]);assert len({rows[i]['train_stream'] for i in (0,6,7)})==3
    return dict(checkpoint=k,parameter_digest=old,rows=rows,base_cal=pilot.evaluate(m,cal),base_hold=pilot.evaluate(m,hold),base_ood=pilot.evaluate(m,ood) if ood is not None else None)

def run(job):
    t,s=job;path=Path('horizon_runs')/f'{t}_{s}.json';torch.manual_seed(s);m=a.Model(t);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False);rng=np.random.default_rng(700000+s);rec=[];start=time.perf_counter()
    for k in range(1,a.STEPS+1):
        step(m,opt,pilot.sample(rng,pilot.BATCH,t),None,k)
        if k in CHECKPOINTS:rec.append(branch(t,s,k,m,opt,rng))
    ref=Path('runs')/f'{t}_{s}_base.pt';w=torch.load(ref,weights_only=True);assert all(torch.equal(x,w[n]) for n,x in m.state_dict().items())
    r=dict(task=t,seed=s,replayed_base_exact=True,prior_base_sha256=a.sha(ref),contexts=rec,base_replay_updates=a.STEPS,branch_updates=len(CHECKPOINTS)*8*N,seconds=time.perf_counter()-start);path.write_text(json.dumps(r,allow_nan=False)+'\n');return r

def analyze(rows):
    groups=[]
    for t,k in itertools.product(a.TASKS,CHECKPOINTS):
        cs=[c for r in rows if r['task']==t for c in r['contexts'] if c['checkpoint']==k];assert len(cs)==len(a.SEEDS)
        for h in HORIZONS[:-1]:
            for family,indices in [('gradient',range(6)),('data_reseed',(0,6,7)),('joint',range(8))]:
                chosen=[];ds=[];dacc=[];dood=[];rho=[]
                for c in cs:
                    get=lambda j,hh:next(q for q in c['rows'][j]['curve'] if q['horizon']==hh)
                    ids=list(indices);sel=min(ids,key=lambda j:get(j,h)['cal'][2]);chosen.append(sel);base=get(0,N);final=get(sel,N);ds.append(final['hold'][2]-base['hold'][2]);dacc.append(100*(final['hold'][0]-base['hold'][0])/base['hold'][1]);
                    if t=='addition':dood.append(100*(final['ood'][0]-base['ood'][0])/base['ood'][1])
                    x=[get(j,h)['cal'][2] for j in ids];y=[get(j,N)['hold'][2] for j in ids];v=float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None;rho.append(v if v is not None and np.isfinite(v) else None)
                groups.append(dict(task=t,checkpoint=k,horizon=h,family=family,chosen=chosen,hold_loss_delta=ds,hold_loss_mean=st.mean(ds),hold_improved=sum(x<0 for x in ds),id_pp=dacc,id_mean=st.mean(dacc),ood_pp=dood,ood_mean=st.mean(dood) if dood else None,rho_median=st.median(v for v in rho if v is not None) if any(v is not None for v in rho) else None))
    return groups
if __name__=='__main__':
    out=Path('horizon_runs');out.mkdir(exist_ok=False);jobs=list(itertools.product(a.TASKS,a.SEEDS));lock=dict(jobs=jobs,checkpoints=CHECKPOINTS,horizons=HORIZONS,branch_updates=N,candidates='same seeded six backward candidates incl ordinary; add two fresh data RNG seeds; ordinary and edge branches share same data continuation',selection='min calibration loss after 1/10/25/50 updates; evaluation after 100 on separately generated diagnostic holdout; no Test; posthoc followup fixed before this branch run',source_sha256=a.sha(__file__),adaptive_sha256=a.sha('adaptive.py'),pilot_sha256=a.sha('pilot.py'),worker=4,threads=1)
    Path('horizon_protocol.json').write_text(json.dumps(lock,indent=2)+'\n');rows=[];start=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):rows.append(r);print(i,len(jobs),r['task'],r['seed'],r['seconds'],flush=True)
    groups=analyze(rows);audit=dict(contexts=sum(len(r['contexts']) for r in rows),branches=sum(len(c['rows']) for r in rows for c in r['contexts']),replay_updates=sum(r['base_replay_updates'] for r in rows),branch_updates=sum(r['branch_updates'] for r in rows),base_replays_exact=len(rows),test_evaluated=0,wall_seconds=time.perf_counter()-start)
    Path('horizon_summary.json').write_text(json.dumps(dict(audit=audit,groups=groups),indent=2,allow_nan=False)+'\n');print(audit,flush=True)
