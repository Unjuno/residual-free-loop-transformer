"""Fixed independent seed confirmation. No outcome-based pruning; test only after complete training."""
import argparse, hashlib, itertools, json, multiprocessing as mp, platform, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
import pilot
from factor import FactorModel
SEEDS=list(range(2026120730,2026120740))
STEPS=1500; VAL_SEED=2026120741; TEST_SEED=2026120742; OOD_TEST_SEED=2026120743; OOD_VAL_SEED=2026120744
EVAL_STEPS=list(range(100,1501,100)); DIAG_STEPS=[1,300,750,1500]
pilot.EDGES.update({'e6_8':((6,8),),'e2_8':((2,8),)})
CONFIGS={'memory':{'A':('A',1,'exact',.001,1.),'F':('B',1,'forwardonly',.001,1.),'G':('B',1,'backwardonly',.001,1.),'B':('B',1,'exact',.001,1.),'A_lr2':('A',1,'exact',.002,1.),'A_clip2':('A',1,'exact',.001,2.)},'addition':{'A0':('A',0,'exact',.001,1.),'e6_8_off':('e6_8',0,'exact',.001,1.),'e6_8_on':('e6_8',1,'exact',.001,1.),'e2_8_on':('e2_8',1,'exact',.001,1.)}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup(task,cell,seed):
    top,res,mode,lr,clip=CONFIGS[task][cell];torch.manual_seed(seed)
    m=FactorModel(top,res,mode) if mode in ('forwardonly','backwardonly') else pilot.Model(top,res,mode)
    return m,mode,lr,clip

def preflight():
    pilot.worker();out=[]
    for seed in SEEDS:
        b=pilot.sample(np.random.default_rng(700000+seed),pilot.BATCH,'memory')
        for cell,refcell in [('F','B'),('G','A')]:
            m,mode,_,_=setup('memory',cell,seed);ref,rm,_,_=setup('memory',refcell,seed)
            assert pilot.digest(m.parameters())==pilot.digest(ref.parameters())
            z,g,_=pilot.grad(ref,b,'exact');zz,gg,_=pilot.grad(m,b,'exact');zm,gm,_=pilot.grad(m,b,mode)
            rel=float((g-gg).norm()/g.norm().clamp_min(1e-30));assert torch.equal(z,zz) and torch.equal(z,zm) and rel<1e-6
            out.append(dict(seed=seed,cell=cell,forward_bitwise=True,exact_relative_error=rel,modified_cos=float(F.cosine_similarity(g,gm,dim=0))))
    return out

def flatten(xs):return torch.cat([x.detach().flatten() for x in xs])
def run(job):
    task,seed,cell,out=job; path=Path(out)/f'{task}_{seed}_{cell}.json'
    if path.exists():
        row=json.loads(path.read_text());assert row['seed']==seed and row['task']==task and row['cell']==cell
        if row['failure'] is None:assert row['updates']==STEPS and sha(path.with_suffix('.pt'))==row['weights_sha256']
        return row
    m,mode,lr,clip=setup(task,cell,seed);init=pilot.digest(m.parameters());params=sum(p.numel() for p in m.parameters())
    rng=np.random.default_rng(700000+seed);val=pilot.sample(np.random.default_rng(VAL_SEED),512,task)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,foreach=False); chain=hashlib.sha256(); updates=0;clips=0;curves=[];diags=[];failure=None;train_sec=0.;wall=time.perf_counter()
    for step in range(1,STEPS+1):
        b=pilot.sample(rng,pilot.BATCH,task);chain.update(bytes.fromhex(pilot.digest(b)))
        exact_g=old=None
        if step in DIAG_STEPS:
            _,exact_g,dd=pilot.grad(m,b,'exact');old=flatten(m.parameters()).clone()
        m.mode=mode; opt.param_groups[0]['lr']=lr*min(1,step/30); opt.zero_grad(set_to_none=True)
        st=time.perf_counter();z=m(b);loss=F.cross_entropy(z,b[-1]);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),clip)
        if not torch.isfinite(loss) or not torch.isfinite(gn):failure='nonfinite';break
        if exact_g is not None:modified=flatten(p.grad for p in m.parameters())
        opt.step();train_sec+=time.perf_counter()-st;updates=step;clips+=int(gn>clip)
        if exact_g is not None:
            displacement=flatten(m.parameters())-old; g=exact_g.double();d=displacement.double()
            with torch.no_grad():after=float(F.cross_entropy(m(b),b[-1]))
            diags.append(dict(step=step,exact_norm=float(g.norm()),clipped_modified_norm=float(modified.norm()),gradient_cos=float(F.cosine_similarity(exact_g,modified,dim=0)),actual_descent_dot=float(-g@d),actual_descent_cos=float(-g@d/(g.norm()*d.norm()).clamp_min(1e-30)),actual_delta_norm=float(d.norm()),same_batch_loss_delta=after-float(loss.detach())))
        if step in EVAL_STEPS:
            v=pilot.evaluate(m,val);curves.append(dict(step=step,val=v,train_seconds=train_sec,train_batch_loss=float(loss.detach()),grad_norm=float(gn)))
    row=dict(task=task,seed=seed,cell=cell,config=list(CONFIGS[task][cell]),updates=updates,failure=failure,params=params,initial_sha256=init,stream_sha256=chain.hexdigest(),clip_count=clips,train_seconds=train_sec,wall_seconds=time.perf_counter()-wall,curve=curves,diagnostics=diags)
    if not failure:
        row['val']=curves[-1]['val'];row['ood_val']=pilot.evaluate(m,pilot.sample(np.random.default_rng(OOD_VAL_SEED),512,task,True)) if task=='addition' else None
        row['first95']=next((x['step'] for x in curves if x['val'][0]/x['val'][1]>=.95),None)
        row['restricted_updates95']=row['first95'] or STEPS
        torch.save(m.state_dict(),path.with_suffix('.pt'));row['weights_sha256']=sha(path.with_suffix('.pt'))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,allow_nan=False)+'\n');tmp.replace(path);return row

def jobs(out):return [(t,s,c,str(out)) for t,cs in CONFIGS.items() for s in SEEDS for c in cs]
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs');p.add_argument('--workers',type=int,default=4);a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True)
    js=jobs(out);assert len(js)==100
    lock=dict(status='fixed before training',base_commit='b0a0b6ad5ed53add89a3608d7c7ab211da383a0e',jobs=js,configs=CONFIGS,seeds=SEEDS,steps=STEPS,train_rng='700000+seed',val_seed=VAL_SEED,ood_val_seed=OOD_VAL_SEED,test_seed=TEST_SEED,ood_test_seed=OOD_TEST_SEED,val_n=512,test_n=2048,ood_test_n=2048,eval_steps=EVAL_STEPS,diag_steps=DIAG_STEPS,workers=a.workers,threads=1,precision='FP32 CPU SDPA deterministic',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu_model=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_limit=Path('/sys/fs/cgroup/memory.max').read_text().strip(),clock='not fixed/measured',source_hashes={p:sha(p) for p in ('pilot.py','factor.py','confirm.py')},primary_family=['memory test G-A (pp)','memory restricted updates A-G (steps; failed=1500, discrete checkpoints)','addition OOD e6_8_off-e6_8_on (pp)','addition OOD e6_8_off-e2_8_on (pp)'],inference='paired t simultaneous 98.75% two-sided intervals (Bonferroni 4); small n, distribution assumption; exact paired sign permutation sensitivity',criteria={'memory_accuracy':'mean >2 pp and lower>0','memory_updates':'mean reduction >10% of A restricted mean and lower>0 plus test accuracy lower>-2 pp','addition':'both mean >2 pp and lower>0'},other='All 100 fixed trainings, no test before complete training. A_lr2/A_clip2/F/B secondary. Actual AdamW displacement at fixed steps on same train batch; not guarantee generalization. Fixed width32 batch16, warmup30, wd .01. No paid compute.')
    lockpath=Path('protocol.json');s=json.dumps(lock,indent=2)+'\n'
    if lockpath.exists():assert lockpath.read_text()==s
    else:lockpath.write_text(s)
    if not Path('preflight.json').exists():Path('preflight.json').write_text(json.dumps(preflight(),indent=2)+'\n')
    st=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,js),1):print(i,len(js),r['task'],r['seed'],r['cell'],r.get('val'),r.get('ood_val'),r.get('first95'),flush=True)
    print('wall_seconds',time.perf_counter()-st,flush=True)
if __name__=='__main__':main()
