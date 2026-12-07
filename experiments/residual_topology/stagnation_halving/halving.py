"""Budget-matched actual adaptive branching; validation-only, fresh seeds."""
import copy, hashlib, itertools, json, multiprocessing as mp, platform, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
import pilot, adaptive as a

SEEDS=tuple(range(2026120830,2026120834)); TASKS=('memory','addition')
MODES=('base','fixed','lr2','periodic','trigger','trigger_random','trigger_data')
BUDGET=1800; CHECK=300; FIRST=600; STAGES=(1,10,50); VAL=2026120840; OOD=2026120841; MON=2026120842
THRESHOLD=.05; TARGET=.95; COST=6+3*9+2*40
assert COST==113

def clone_rng(r):
    z=np.random.default_rng();z.bit_generator.state=copy.deepcopy(r.bit_generator.state);return z

def make(t,s,lr):
    torch.manual_seed(s);m=a.Model(t);o=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,foreach=False);return m,o

def clone(t,m,opt,rng,chain,lr):
    n=a.Model(t);n.load_state_dict(copy.deepcopy(m.state_dict()));o=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=.01,foreach=False);o.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert pilot.digest(n.parameters())==pilot.digest(m.parameters()) and a.equal(a.state(opt,list(m.parameters())),a.state(o,list(n.parameters())))
    return n,o,clone_rng(rng),chain.copy()

def train_step(t,m,o,rng,chain,step,c,lr):
    b=pilot.sample(rng,pilot.BATCH,t);chain.update(bytes.fromhex(pilot.digest(b)));o.param_groups[0]['lr']=lr*min(1,step/30);o.zero_grad(set_to_none=True)
    loss=F.cross_entropy(m(b,c),b[-1]);loss.backward();gn=torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.)
    if not (torch.isfinite(loss) and torch.isfinite(gn)):raise FloatingPointError(f'nonfinite step {step}')
    o.step();return float(loss.detach()),int(gn>1)

def sample(t,s,k,kind,n=64,ood=False):return pilot.sample(np.random.default_rng(np.random.SeedSequence([s,k,kind,7813])),n,t,ood)

def explore(t,s,p,m,opt,rng,chain,mode,lr):
    original=pilot.digest(m.parameters());os=a.state(opt,list(m.parameters()));seeded,_=a.candidates(s,p+1)
    if mode=='trigger_data':pool=[(None,None)]+[(None,[s,p,9221,j]) for j in range(1,6)]
    else:pool=[(None,None),(a.FIXED,None),(seeded[2],None),(seeded[4],None),(None,[s,p,9221,4]),(None,[s,p,9221,5])]
    branches={};rec=[];active=list(range(6));spent=0;scoring=0;clip={};crng=np.random.default_rng(np.random.SeedSequence([s,p,8892]));start=time.perf_counter()
    for j,(c,rs) in enumerate(pool):
        n,o,r,h=clone(t,m,opt,rng,chain,lr)
        if rs is not None:r=np.random.default_rng(np.random.SeedSequence(rs))
        branches[j]=(n,o,r,h);clip[j]=0
    prev=0
    for stage,keep in zip(STAGES,(3,2,1)):
        cal=sample(t,s,p,100+stage);vals={}
        for j in active:
            n,o,r,h=branches[j]
            for u in range(prev+1,stage+1):
                _,cl=train_step(t,n,o,r,h,p+u,pool[j][0],lr);clip[j]+=cl;spent+=1
            vals[j]=pilot.evaluate(n,cal);scoring+=1
        if mode=='trigger_random':
            if keep==1:survive=[int(crng.choice(active))]
            else:survive=[0]+[int(j) for j in crng.choice([j for j in active if j!=0],size=keep-1,replace=False)]
        elif keep==1:survive=[min(active,key=lambda j:(vals[j][2],j))]
        else:survive=[0]+sorted([j for j in active if j!=0],key=lambda j:(vals[j][2],j))[:keep-1]
        rec.append(dict(horizon=stage,active=active,scores={str(j):v for j,v in vals.items()},survive=survive))
        for j in list(branches):
            if j not in survive and (keep!=1 or j!=0):del branches[j]
        active=survive;prev=stage
    assert spent==COST and scoring==11
    j=active[0];n,o,r,h=branches[j]
    hold=sample(t,s,p,211,128);bh=pilot.evaluate(branches[0][0],hold);wh=pilot.evaluate(n,hold)
    oo=sample(t,s,p,212,128,True) if t=='addition' else None
    od=None if oo is None else [pilot.evaluate(branches[0][0],oo),pilot.evaluate(n,oo)]
    assert pilot.digest(m.parameters())==original and a.equal(os,a.state(opt,list(m.parameters())))
    assert all(float(q['step'])==p+50 for q in o.state.values())
    event=dict(progress_before=p,pool=pool,stages=rec,chosen=j,spent=spent,scoring_calls=scoring,holdout_calls=2+(2 if oo is not None else 0),hold_base=bh,hold_chosen=wh,ood_diagnostic=od,chosen_stream=h.hexdigest(),seconds=time.perf_counter()-start,chosen_clip=clip[j])
    return n,o,r,h,event

def run(job):
    t,s,mode=job;path=Path('runs')/f'{t}_{s}_{mode}.json';assert not path.exists();lr=.002 if mode=='lr2' else .001;m,opt=make(t,s,lr);ih=pilot.digest(m.parameters());rng=np.random.default_rng(700000+s);chain=hashlib.sha256()
    monitor=pilot.sample(np.random.default_rng(MON),128,t);val=pilot.sample(np.random.default_rng(VAL),512,t);ood=pilot.sample(np.random.default_rng(OOD),512,t,True) if t=='addition' else None
    prog=spent=clips=0;events=[];checks=[];curve=[];sec=0.;last=None;next_curve=300;failure=None;wall=time.perf_counter()
    def evaluate():return dict(budget=spent,progress=prog,seconds=sec,val=pilot.evaluate(m,val),ood=pilot.evaluate(m,ood) if ood is not None else None)
    try:
        while spent<BUDGET:
            if prog and prog%CHECK==0:
                st=time.perf_counter();v=pilot.evaluate(m,monitor);sec+=time.perf_counter()-st
                improvement=None if last is None else (last[2]-v[2])/max(last[2],1e-12)
                gate=bool(prog>=FIRST and improvement is not None and improvement<THRESHOLD and v[0]/v[1]<TARGET);last=v
                can=spent+COST<=BUDGET
                take=can and prog>=FIRST and (mode=='periodic' or (mode.startswith('trigger') and gate))
                checks.append(dict(progress=prog,budget=spent,monitor=v,relative_improvement=improvement,trigger=gate,explore=take))
                if take:
                    st=time.perf_counter();m,opt,rng,chain,e=explore(t,s,prog,m,opt,rng,chain,mode,lr);sec+=time.perf_counter()-st;spent+=e['spent'];prog+=STAGES[-1];clips+=e['chosen_clip'];events.append(e)
            if spent<BUDGET:
                st=time.perf_counter();_,c=train_step(t,m,opt,rng,chain,prog+1,a.FIXED if mode=='fixed' else None,lr);sec+=time.perf_counter()-st;spent+=1;prog+=1;clips+=c
            if spent>=next_curve or spent==BUDGET:
                curve.append(evaluate());next_curve=((spent//300)+1)*300
    except FloatingPointError as e:failure=str(e)
    if failure is None:
        assert spent==BUDGET and spent-prog==len(events)*(COST-STAGES[-1]);assert all(float(q['step'])==prog for q in opt.state.values())
        w=path.with_suffix('.pt');torch.save(m.state_dict(),w)
        torch.manual_seed(s);ref=pilot.Model('A',t=='memory','native');ref.load_state_dict(m.state_dict());b=sample(t,s,0,888,32);assert torch.equal(ref(b),m(b))
    row=dict(task=t,seed=s,mode=mode,budget=spent,progress=prog,failure=failure,params=sum(p.numel() for p in m.parameters()),initial=ih,stream=chain.hexdigest(),seconds=sec,wall_seconds=time.perf_counter()-wall,clip_retained=clips,events=events,checks=checks,curve=curve,weights_sha256=a.sha(w) if failure is None else None,deploy_equal=failure is None)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,allow_nan=False)+'\n');tmp.replace(path);return row

def preflight():
    pilot.worker();rows=[]
    for t in TASKS:
        s=SEEDS[0];m,o=make(t,s,.001);r=np.random.default_rng(700000+s);h=hashlib.sha256()
        for k in range(1,4):train_step(t,m,o,r,h,k,None,.001)
        n,no,nr,nh=clone(t,m,o,r,h,.001)
        b=sample(t,s,3,23,16);cs,_=a.candidates(s,4)
        assert all(torch.equal(m(b),m(b,c)) for c in cs)
        for k in range(4,9):train_step(t,m,o,r,h,k,None,.001);train_step(t,n,no,nr,nh,k,None,.001)
        assert pilot.digest(n.parameters())==pilot.digest(m.parameters()) and a.equal(a.state(o,list(m.parameters())),a.state(no,list(n.parameters()))) and h.hexdigest()==nh.hexdigest()
        rows.append(dict(task=t,clone_replay_exact=True,forward_equal=True))
    return rows

if __name__=='__main__':
    Path('runs').mkdir(exist_ok=False);jobs=list(itertools.product(TASKS,SEEDS,MODES));np.random.default_rng(12347).shuffle(jobs)
    lock=dict(jobs=jobs,base_commit='03b439ee686830fc5450015e340542cd7f97cf13',seeds=SEEDS,train_rng='700000+seed; selected data branch continues reseeded stream',val=VAL,ood_val=OOD,monitor=MON,monitor_n=128,eval_n=512,budget=BUDGET,check_interval=CHECK,first_search=FIRST,trigger='relative monitor ID CE reduction from previous 300 retained steps <.05 and monitor accuracy <.95; periodic ignores condition; no search if insufficient budget',horizons=STAGES,candidate_counts=[6,3,2],cost=COST,retained_per_search=50,calibration='fresh deterministic 64 ID examples at each stage; ordinary always survives until final; random matched random pruning and selection; separate ID128/OOD128 diagnostics not used for selection',policy='commit winner weights, moments, and RNG; subsequent ordinary updates (except fixed baseline); equal actual gradient-update budget includes discarded branches; lr2 baseline lr=.002, others .001, clip1 wd.01 warmup30',task_local={'memory':True,'addition':False},python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_limit=Path('/sys/fs/cgroup/memory.max').read_text().strip(),workers=4,threads=1,precision='CPU FP32 deterministic',clock='not fixed or measured',batch=pilot.BATCH,width=pilot.WIDTH,source_sha256={p:a.sha(p) for p in ('pilot.py','adaptive.py','halving.py')},test='not generated',analysis='all cells, final ID memory and OOD addition; paired descriptive differences vs base and random; cost counts and time; no confirmatory superiority claim')
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();Path('preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',pf,flush=True);start=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['budget'],r['progress'],len(r['events']),r['curve'][-1],r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
