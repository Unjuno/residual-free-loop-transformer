"""Exploratory residual improvement, distinct from residual-free search. Exact autograd."""
import hashlib,itertools,json,multiprocessing as mp,platform,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import pilot
SEEDS=(2026121600,2026121601,2026121602); STEPS=1800
TASKS=('memory','addition'); MODES=('plain','standard','attention','mlp','half_fixed','half_rotate','fixed025','fade025','normcap','orthcap')
VAL=2026121610;OOD=2026121611
class Model(pilot.Model):
    def __init__(self,mode):
        super().__init__('A',False,'native');self.policy=mode;self.progress=0
        self.register_buffer('channels',torch.arange(pilot.WIDTH),persistent=False)
    def forward(self,b,capture=False):
        src,dst,start,bits,_=b
        x=torch.cat([self.src(src)+self.dst(dst)+self.role.weight[0],(self.src(start)+self.hop(bits)+self.role.weight[1])[:,None]],1)
        self.input_state=x
        if capture:x.retain_grad()
        for j,op in enumerate(self.ops):
            u=op(x,self.mask);p=self.policy
            if p=='plain':y=u
            elif p=='standard':y=x+u
            elif p=='attention':y=x+u if j%2==0 else u
            elif p=='mlp':y=x+u if j%2==1 else u
            elif p.startswith('half_'):
                mask=(self.channels<16) if p=='half_fixed' or j%2==0 else (self.channels>=16)
                y=u+x*mask
            elif p=='fixed025':y=u+.25*x
            elif p=='fade025':y=u+(1-.75*min(self.progress/1200,1.))*x
            else:
                if p=='orthcap':u=u-x*((u*x).sum(-1,keepdim=True)/(x.square().sum(-1,keepdim=True)+1e-8))
                cap=(x.square().sum(-1,keepdim=True)+1e-8).sqrt()/(u.square().sum(-1,keepdim=True)+1e-8).sqrt()
                y=x+u*cap.clamp(max=1.)
            x=y
        return self.head(self.norm(x[:,-1]))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(job):
    task,seed,mode=job;path=Path('runs')/f'{task}_{seed}_{mode}.json';assert not path.exists();torch.manual_seed(seed);m=Model(mode);initial=pilot.digest(m.parameters());params=sum(p.numel() for p in m.parameters());rng=np.random.default_rng(700000+seed);chain=hashlib.sha256();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False);val=pilot.sample(np.random.default_rng(VAL),512,task);ood=pilot.sample(np.random.default_rng(OOD),512,task,True) if task=='addition' else None;curves=[];done=clips=0;failure=None;sec=0.
    for step in range(1,STEPS+1):
        m.progress=step-1;b=pilot.sample(rng,pilot.BATCH,task);chain.update(bytes.fromhex(pilot.digest(b)));opt.param_groups[0]['lr']=.001*min(1,step/30);opt.zero_grad(set_to_none=True);start=time.perf_counter();z=m(b);loss=F.cross_entropy(z,b[-1]);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(gn):failure='nonfinite';break
        opt.step();sec+=time.perf_counter()-start;done=step;clips+=int(gn>1)
        if step in (300,600,900,1200,1500,1800):
            m.progress=step;curves.append(dict(step=step,val=pilot.evaluate(m,val),ood=pilot.evaluate(m,ood) if ood is not None else None,seconds=sec))
    r=dict(task=task,seed=seed,mode=mode,steps=done,failure=failure,params=params,initial=initial,stream=chain.hexdigest(),seconds=sec,clips=clips,curve=curves,progress=m.progress)
    if failure is None:
        torch.save(m.state_dict(),path.with_suffix('.pt'));r['weights_sha256']=sha(path.with_suffix('.pt'))
    path.write_text(json.dumps(r,allow_nan=False)+'\n');return r

def preflight():
    pilot.worker();b=pilot.sample(np.random.default_rng(19),16,'memory');rows=[]
    for mode,res in [('plain',False),('standard',True)]:
        torch.manual_seed(SEEDS[0]);m=Model(mode);torch.manual_seed(SEEDS[0]);ref=pilot.Model('A',res,'native');assert pilot.digest(m.parameters())==pilot.digest(ref.parameters());z=m(b);zz=ref(b);assert torch.equal(z,zz);g=torch.autograd.grad(F.cross_entropy(z,b[-1]),m.parameters());gg=torch.autograd.grad(F.cross_entropy(zz,b[-1]),ref.parameters());assert all(torch.equal(a,b) for a,b in zip(g,gg));rows.append(dict(mode=mode,forward_equal=True,gradient_equal=True))
    for mode in MODES:
        torch.manual_seed(SEEDS[0]);m=Model(mode);z=m(b);g=torch.autograd.grad(F.cross_entropy(z,b[-1]),m.parameters());assert torch.isfinite(z).all() and all(torch.isfinite(a).all() for a in g)
    return rows
if __name__=='__main__':
    Path('runs').mkdir(exist_ok=False);jobs=list(itertools.product(TASKS,SEEDS,MODES));np.random.default_rng(42).shuffle(jobs)
    lock=dict(base_commit='403212734b9194e7f5e34a3adb2804a8f5a76965',jobs=jobs,steps=STEPS,seed=SEEDS,train_rng='700000+seed',val=VAL,ood=OOD,n=512,mode=MODES,fade='skip 1 -> .25 over 1200 retained updates',normcap='identity + update with norm <= state norm (epsilon 1e-8)',orthcap='remove parallel component with epsilon then normcap',selection='exploratory, no Test, compare standard and plain; no pruning',precision='CPU FP32 deterministic',workers=4,threads=1,batch=16,width=32,lr=.001,clip=1,wd=.01,warmup=30,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),clock='not fixed/measured',source_sha256={p:sha(p) for p in ('pilot.py','selective.py')})
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');Path('preflight.json').write_text(json.dumps(preflight(),indent=2)+'\n');start=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['curve'][-1] if r['curve'] else None,r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
