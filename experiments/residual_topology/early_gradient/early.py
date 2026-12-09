"""Early-only residual path approximation; paired frozen protocol; no test-guided selection."""
import copy, hashlib, json, math, multiprocessing as mp, os, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import pilot, adaptive as ad, train_feedback as tf
ROOT=Path(__file__).resolve().parent
SEEDS=tuple(range(2026122600,2026122610)); MODES=('bp','hybrid','early_adapt','early_fixed','random_early','random_late')
STEPS=1800; CUTOFF=300; EXTEND=3600; VAL=2026122610; OOD=2026122611; TEST=2026122612; OODTEST=2026122613
CHECKS=(50,100,150,200,250,300,600,900,1200,1500,1800)
COUNTS=('input_vjps','parameter_vjps','head_vjps','full_bp','prefix_vjps')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def make(seed):
    m,n,ps,gr=tf.setup(seed)
    opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False)
    return m,ps,gr,opt,np.random.default_rng(700000+seed)
def save_state(m,opt,rng):return copy.deepcopy(m.state_dict()),copy.deepcopy(opt.state_dict()),copy.deepcopy(rng.bit_generator.state)
def load_state(seed,state):
    m,ps,gr,opt,rng=make(seed);m.load_state_dict(state[0]);opt.load_state_dict(state[1]);rng.bit_generator.state=copy.deepcopy(state[2]);return m,ps,gr,opt,rng
def step(m,ps,gr,opt,b,mode,t,diagnose):
    opt.zero_grad(set_to_none=True);start=time.process_time();wall=time.perf_counter()
    z,loss,gs,s=ad.gradient(m,b,ps,gr,mode)
    gradcpu=time.process_time()-start;gradwall=time.perf_counter()-wall
    d=None;diagcpu=0.
    if diagnose and mode!='bp':
        start=time.process_time();zz,ll,g,_=ad.gradient(m,b,ps,gr,'bp');assert torch.equal(z,zz) and ll==loss
        d=ad.error_metrics(gs,g,gr);diagcpu=time.process_time()-start
    start=time.process_time();wall=time.perf_counter()
    for p,g in zip(ps,gs):p.grad=g
    norm=float(torch.nn.utils.clip_grad_norm_(ps,1.));assert math.isfinite(norm) and math.isfinite(loss)
    opt.param_groups[0]['lr']=.001*min(1.,t/30);opt.step()
    cpu=gradcpu+time.process_time()-start;walltime=gradwall+time.perf_counter()-wall
    return dict(step=t,loss=loss,grad_norm=norm,cpu=cpu,wall=walltime,diagnostic=d,diagnostic_cpu=diagcpu,**s)
def one(seed,arm,initial=None,prefix=None,schedule=(),end=STEPS):
    start_step=CUTOFF if initial is not None else 0
    m,ps,gr,opt,rng=load_state(seed,initial) if initial is not None else make(seed)
    initial_hash=pilot.digest(tf.setup(seed)[2]);chain=hashlib.sha256();trace=[];curve=[];branch=None
    if prefix is not None:
        trace=copy.deepcopy(prefix['trace']);curve=copy.deepcopy(prefix['curve'])
        for r in trace:chain.update(bytes.fromhex(r['batch_sha']))
    val=pilot.sample(np.random.default_rng(VAL),512,'addition');ood=pilot.sample(np.random.default_rng(OOD),512,'addition',True)
    sched=set(schedule);total_cpu=sum(r['cpu']+r['data_cpu'] for r in trace);total_wall=sum(r['wall']+r['data_wall'] for r in trace);checkpoints=[];diagnostic_count=0
    for t in range(start_step+1,end+1):
        tick=time.process_time();wall=time.perf_counter();b=pilot.sample(rng,16,'addition');bh=pilot.digest(b);chain.update(bytes.fromhex(bh));data_cpu=time.process_time()-tick;data_wall=time.perf_counter()-wall
        mode='hybrid_010' if arm=='hybrid' or (arm=='early_adapt' and t<=CUTOFF) else 'k4' if (arm=='early_fixed' and t<=CUTOFF) or t in sched else 'bp'
        # Diagnose only at locked checkpoints; separate diagnostic cost.
        r=step(m,ps,gr,opt,b,mode,t,diagnose=(t in CHECKS));r.update(batch_sha=bh,data_cpu=data_cpu,data_wall=data_wall)
        trace.append(r);total_cpu+=r['cpu']+data_cpu;total_wall+=r['wall']+data_wall
        if t in CHECKS:curve.append(dict(step=t,id=pilot.evaluate(m,val),ood=pilot.evaluate(m,ood),cpu=total_cpu,wall=total_wall))
        if arm=='hybrid' and t==CUTOFF:
            branch=(save_state(m,opt,rng),dict(trace=copy.deepcopy(trace),curve=copy.deepcopy(curve)))
        if arm=='bp' and (t==STEPS or (t>STEPS and t%100==0)):
            path=ROOT/'runs'/f'{seed}_bp_{t}.pt';torch.save(m.state_dict(),path);checkpoints.append(dict(step=t,path=path.name,sha256=sha(path),cpu=total_cpu,wall=total_wall))
        if t==STEPS:
            path=ROOT/'runs'/f'{seed}_{arm}.pt';torch.save(m.state_dict(),path);final=dict(path=path.name,sha256=sha(path),state_sha=pilot.digest(m.parameters()),cpu=total_cpu,wall=total_wall,stream=chain.hexdigest(),id=curve[-1]['id'],ood=curve[-1]['ood'])
    if arm=='bp' and end>STEPS:assert checkpoints[-1]['step']==end
    approx=[r['step'] for r in trace[:STEPS] if r['stop']=='threshold' or r['mode']=='k4']
    row=dict(seed=seed,arm=arm,steps=end,initial=initial_hash,params=sum(p.numel() for p in ps),trace=trace,curve=curve,final=final,approx=approx,schedule=sorted(sched),checkpoints=checkpoints,reused_prefix=start_step,counts={k:sum(r[k] for r in trace) for k in COUNTS})
    dump(ROOT/'runs'/f'{seed}_{arm}.json',row)
    print('DONE',seed,arm,final['id'][0],final['ood'][0],len(approx),round(final['cpu'],3),flush=True)
    return row,branch

def job(seed):
    try:
        with sdpa_kernel(SDPBackend.MATH):
            # Hybrid prefix is computed once and cloned with optimizer and RNG.
            h,branch=one(seed,'hybrid');assert branch is not None
            e,_=one(seed,'early_adapt',*branch)
            assert e['trace'][:CUTOFF]==h['trace'][:CUTOFF]
            n=sum(t<=CUTOFF for t in h['approx']);rng=np.random.default_rng(np.random.SeedSequence([seed,26001]));early=rng.choice(np.arange(1,CUTOFF+1),size=n,replace=False);late=rng.choice(np.arange(CUTOFF+1,STEPS+1),size=n,replace=False)
            for arm,schedule in [('early_fixed',()),('random_early',early.tolist()),('random_late',late.tolist())]:one(seed,arm,schedule=schedule)
            one(seed,'bp',end=EXTEND)
        return seed
    except BaseException:
        (ROOT/'runs'/f'{seed}.failure.txt').write_text(traceback.format_exc());raise

def protocol():
    return dict(base_commit='d2c1319fac079f06708aa37e3712a1e4d365ccbf',seeds=SEEDS,modes=MODES,steps=STEPS,cutoff=CUTOFF,extension=EXTEND,validation=[VAL,OOD,512],locked_test=[TEST,OODTEST,2048],checks=CHECKS,model='A residual-on width32, 8 untied sublayers, 4 heads, 17 tokens, 51424 parameters, batch16',optimizer='AdamW .001, wd .01, global clip1, warmup30, foreach=False; no reset at switch',policy='Hybrid identical to prior max4 tau .10; early_adapt uses exact shared prefix then native BP; early_fixed k4 all steps 1..300; random_early and random_late k4 count matched to each hybrid prefix; late sampled from 301..1800; random independent RNG; all other steps BP; no eval-based choices. BP extension uses same optimizer and stream. Hybrid computed first, then early_adapt, fixed, random early/late, then BP; within-seed execution order not randomized. Timing includes data sampling/hash, forward, VJP, stop, clip, optimizer; excludes diagnostics, validation, snapshots/IO. Prefix time attributed logically to both arms. Process CPU time primary; wall secondary, not controlled hardware throughput. Baseline checkpoints 1800..3600 every100. Time-match choose largest checkpoint with CPU <= candidate final CPU, only if candidate budget >= BP1800 and <= BP3600; else not matched. No inference/selection from Test until all 60 finished.',primary='Six two-sided paired t intervals, Bonferroni familywise 95%: early_adapt vs BP OOD and ID, early_fixed vs BP OOD and ID, early_adapt vs random_early OOD, random_early vs random_late OOD. All on fresh locked test; no selection after test. Eligibility per early_adapt/fixed: mean OOD gain >2pp, adjusted lower>0, adjusted ID lower>-2pp, median CPU ratio<=1.10. Otherwise not adopted. Other comparisons exploratory. Timing matched results descriptive, no GPU claim.',sources={p.name:sha(p) for p in sorted(ROOT.glob('*.py'))},prior_sources={p.name:sha(p) for p in sorted((ROOT/'prior').glob('*.py'))},prior_archive_sha256=sha('/workspace/scratch/f4ef2671bd8f/adaptive_depth_20261209_full.zip'),environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),clock='not fixed or measured',workers=4,threads=1,backend='CPU FP32 math SDPA, deterministic'))
def preflight():
    pilot.worker();checks=[]
    with sdpa_kernel(SDPBackend.MATH):
        for s in SEEDS[:2]:
            m,ps,gr,opt,rng=make(s);b=pilot.sample(rng,16,'addition');z,l,g,_=ad.gradient(m,b,ps,gr,'bp');zz,ll,gg,info=ad.gradient(m,b,ps,gr,'hybrid_010',force_fallback=True);err=ad.error_metrics(gg,g,gr)['relative_error'];assert torch.equal(z,zz) and l==ll and err<2e-5
            step(m,ps,gr,opt,b,'k4',1,False);state=save_state(m,opt,rng);a,p,groups,o,r=load_state(s,state);b=pilot.sample(rng,16,'addition');bb=pilot.sample(r,16,'addition');assert pilot.digest(b)==pilot.digest(bb);step(m,ps,gr,opt,b,'bp',2,False);step(a,p,groups,o,bb,'bp',2,False);assert all(torch.equal(x,y) for x,y in zip(ps,p));assert all(torch.equal(opt.state[x][k],o.state[y][k]) for x,y in zip(ps,p) for k in opt.state[x]);checks.append(dict(seed=s,exact_error=err,clone_equal=True))
    dump(ROOT/'preflight.json',dict(passed=True,cases=checks,optimizer_updates=6))
if __name__=='__main__':
    if '--lock' in sys.argv:
        assert not (ROOT/'protocol.json').exists();dump(ROOT/'protocol.json',protocol());preflight();print('LOCKED',sha(ROOT/'protocol.json'),flush=True)
    else:
        assert json.loads((ROOT/'protocol.json').read_text())==json.loads(json.dumps(protocol()));assert json.loads((ROOT/'preflight.json').read_text())['passed'];(ROOT/'runs').mkdir(exist_ok=False);start=time.perf_counter()
        with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
            for s in pool.imap_unordered(job,SEEDS):print('SEED COMPLETE',s,flush=True)
        dump(ROOT/'completion.json',dict(seeds=len(SEEDS),wall=time.perf_counter()-start,protocol_sha256=sha(ROOT/'protocol.json')))
