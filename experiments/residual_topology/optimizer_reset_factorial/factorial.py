"""All AdamW reset masks and fixed independent full-reset confirmation. Shared prefixes."""
import copy, hashlib, itertools, json, multiprocessing as mp, platform, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
import pilot
SEEDS=tuple(range(2026120900,2026120910)); GRID=SEEDS[:3]
MASKS=tuple(''.join(map(str,x)) for x in itertools.product((0,1),repeat=3))
STEPS=1800; MON=2026120911; VAL=2026120912; OOD_VAL=2026120913; TEST=2026120914; OOD_TEST=2026120915
LR=.001; B1=.9; B2=.999; EPS=1e-8; WD=.01; CLIP=1.
BASE='166c7453e9fc09da9ea5bf993d59ffebf7669bfe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def optimizer(m):return torch.optim.AdamW(m.parameters(),lr=LR,betas=(B1,B2),eps=EPS,weight_decay=WD,foreach=False,fused=False)
def reset(o,mask):
    for s in o.state.values():
        for b,key in zip(mask,('exp_avg','exp_avg_sq','step')):
            if b=='1':s[key].zero_()
def state_summary(o):
    return dict(m_norm=float(sum(s['exp_avg'].double().square().sum() for s in o.state.values()).sqrt()),v_norm=float(sum(s['exp_avg_sq'].double().square().sum() for s in o.state.values()).sqrt()),step=sorted(set(int(s['step'].item()) for s in o.state.values())))
def clone(m,o,rng,chain,local):
    n=pilot.Model('A',local,'native');n.load_state_dict(copy.deepcopy(m.state_dict()));no=optimizer(n);no.load_state_dict(copy.deepcopy(o.state_dict()));r=np.random.default_rng();r.bit_generator.state=copy.deepcopy(rng.bit_generator.state)
    assert pilot.digest(m.parameters())==pilot.digest(n.parameters())
    for p,q in zip(m.parameters(),n.parameters()):
        for key in o.state[p]:assert torch.equal(o.state[p][key],no.state[q][key])
    return n,no,r,chain.copy()
def step(m,o,rng,chain,task,k):
    b=pilot.sample(rng,pilot.BATCH,task);chain.update(bytes.fromhex(pilot.digest(b)));o.param_groups[0]['lr']=LR*min(1,k/30);o.zero_grad(set_to_none=True)
    z=m(b);loss=F.cross_entropy(z,b[-1]);loss.backward();gn=torch.nn.utils.clip_grad_norm_(list(m.parameters()),CLIP)
    if not (torch.isfinite(loss) and torch.isfinite(gn)):raise FloatingPointError('loss/gradient')
    o.step();return float(loss.detach()),int(gn>CLIP)
def run(job):
    task,local,seed,masks=job; out=Path('runs');torch.manual_seed(seed);m=pilot.Model('A',local,'native');o=optimizer(m);rng=np.random.default_rng(700000+seed);chain=hashlib.sha256();initial=pilot.digest(m.parameters());params=sum(p.numel() for p in m.parameters())
    monitor=pilot.sample(np.random.default_rng(MON),128,task);val=pilot.sample(np.random.default_rng(VAL),512,task);ood=pilot.sample(np.random.default_rng(OOD_VAL),512,task,True) if task=='addition' else None
    last=None;checks=[];curve=[];clips=0;start=time.perf_counter();first=None;prefix_sec=0.;prefix_steps=0
    def ev(m,k):return dict(step=k,val=pilot.evaluate(m,val),ood=pilot.evaluate(m,ood) if ood is not None else None)
    def check(m,k,last):
        mon=pilot.evaluate(m,monitor);improvement=None if last is None else (last[2]-mon[2])/max(last[2],1e-12);gate=k>=600 and improvement is not None and improvement<.05 and mon[0]/mon[1]<.95
        return dict(step=k,monitor=mon,improvement=improvement,gate=gate),mon
    for k in range(1,STEPS+1):
        tick=time.perf_counter();_,cl=step(m,o,rng,chain,task,k);prefix_sec+=time.perf_counter()-tick;prefix_steps=k;clips+=cl
        if k%300==0:
            curve.append(ev(m,k))
            if k<STEPS:
                tick=time.perf_counter();c,last=check(m,k,last);prefix_sec+=time.perf_counter()-tick;checks.append(c)
                if c['gate']:first=k;break
    result=[];actual=prefix_steps
    for mask in masks:
        n,no,nr,nh=clone(m,o,rng,chain,local);cs=copy.deepcopy(checks);cv=copy.deepcopy(curve);ls=copy.deepcopy(last);cl=clips;seconds=prefix_sec;events=[];done=prefix_steps;failure=None
        try:
            if first is not None:
                def intervention(k):
                    if mask=='000':return
                    before=state_summary(no);p=pilot.digest(n.parameters());reset(no,mask);after=state_summary(no);assert p==pilot.digest(n.parameters());events.append(dict(step=k,before=before,after=after))
                tick=time.perf_counter();intervention(first);seconds+=time.perf_counter()-tick
                for k in range(first+1,STEPS+1):
                    tick=time.perf_counter();_,c=step(n,no,nr,nh,task,k);seconds+=time.perf_counter()-tick;done=k;actual+=1;cl+=c
                    if k%300==0:
                        cv.append(ev(n,k))
                        if k<STEPS:
                            tick=time.perf_counter();ck,ls=check(n,k,ls);cs.append(ck)
                            if ck['gate']:intervention(k)
                            seconds+=time.perf_counter()-tick
        except FloatingPointError as e:failure=str(e)
        row=dict(task=task,local=local,seed=seed,mask=mask,steps=done,failure=failure,params=params,initial=initial,stream=nh.hexdigest(),first_trigger=first,events=events,checks=cs,curve=cv,clips=cl,seconds=seconds,prefix_steps=prefix_steps)
        path=out/f'{task}_{local}_{seed}_{mask}.json'
        if failure is None:
            torch.save(n.state_dict(),path.with_suffix('.pt'));row['weight_sha256']=sha(path.with_suffix('.pt'))
        path.write_text(json.dumps(row,allow_nan=False)+'\n');result.append(row)
        print('CELL',task,local,seed,mask,done,cv[-1],len(events),failure,flush=True)
    summary=dict(task=task,local=local,seed=seed,masks=masks,prefix_steps=prefix_steps,first_trigger=first,physical_updates=actual,logical_completed=sum(r['steps'] for r in result),n_failed=sum(r['failure'] is not None for r in result),wall=time.perf_counter()-start)
    (out/f'panel_{task}_{local}_{seed}.json').write_text(json.dumps(summary)+'\n');return summary

def preflight():
    pilot.worker(); torch.manual_seed(1);m=pilot.Model('A',0,'native');o=optimizer(m);rng=np.random.default_rng(1);chain=hashlib.sha256()
    for k in range(1,5):step(m,o,rng,chain,'addition',k)
    results=[]
    for mask in MASKS:
        n,no,r,h=clone(m,o,rng,chain,0);before=state_summary(no);reset(no,mask);after=state_summary(no)
        assert pilot.digest(n.parameters())==pilot.digest(m.parameters())
        for index,key in enumerate(('exp_avg','exp_avg_sq','step')):
            for p,q in zip(m.parameters(),n.parameters()):
                assert torch.equal(no.state[q][key],torch.zeros_like(o.state[p][key]) if mask[index]=='1' else o.state[p][key])
        if mask=='111':
            fresh=pilot.Model('A',0,'native');fresh.load_state_dict(copy.deepcopy(m.state_dict()));fo=optimizer(fresh);rr=np.random.default_rng();rr.bit_generator.state=copy.deepcopy(rng.bit_generator.state);hh=chain.copy()
            step(n,no,r,h,'addition',5);step(fresh,fo,rr,hh,'addition',5)
            assert all(torch.equal(p,q) for p,q in zip(n.parameters(),fresh.parameters()));assert h.hexdigest()==hh.hexdigest()
        results.append(dict(mask=mask,before=before,after=after))
    return results

def jobs():
    j=[(t,l,s,MASKS) for t,l,s in itertools.product(('memory','addition'),(0,1),GRID)]
    j += [('addition',0,s,('000','111')) for s in SEEDS[3:]]
    return sorted(j,key=lambda x:(not(x[0]=='addition' and x[1]==0),x[0],x[1],x[2]))
def main():
    Path('runs').mkdir(exist_ok=False);js=jobs();assert sum(len(j[3]) for j in js)==110
    lock=dict(base_commit=BASE,jobs=js,steps=STEPS,mask_bits=['exp_avg','exp_avg_sq','step'],grid_seeds=GRID,confirm_seeds=SEEDS,train_rng='700000+seed',monitor_seed=MON,val_seed=VAL,ood_val_seed=OOD_VAL,test_seed=TEST,ood_test_seed=OOD_TEST,monitor_n=128,val_n=512,test_n=2048,trigger='every300 steps after600 through1500; relative ID monitor CE reduction <0.05 and accuracy <95%',lr=LR,betas=[B1,B2],eps=EPS,wd=WD,clip=CLIP,warmup=30,batch=pilot.BATCH,width=pilot.WIDTH,precision='CPU FP32 deterministic SDPA',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_limit=Path('/sys/fs/cgroup/memory.max').read_text().strip(),workers=4,clock='not controlled/measured',source_hashes={p:sha(p) for p in ('pilot.py','factorial.py')},primary='Mod4 local-off 111 vs 000 on all ten new seeds; fixed before training. OOD and ID paired simultaneous two-sided 97.5% t intervals (Bonferroni 2). PASS if mean OOD gain >2pp and CI lower>0 AND ID CI lower>-2pp; not latency test. No Test on other variants, validation only.',no_test_before_training='all110 records must be complete before evaluation',sharing='compute common deterministic prefix once, no intervention until first trigger; count logical budgets and physically executed update calls separately; timing reconstructed prefix+branch, excludes routine validation',limitations='counter-only resets bias correction with old moments; factorial isolates actions not pure mathematical mechanism; no extra data reseed or LR control in this grid')
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();Path('preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',len(pf),'jobs',len(js),flush=True);st=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,js),1):print('PANEL',i,len(js),r,flush=True)
    print('wall',time.perf_counter()-st,flush=True)
if __name__=='__main__':main()
