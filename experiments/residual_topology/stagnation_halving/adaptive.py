"""Seeded virtual backward edges with exact cloned AdamW; paired validation-only pilot."""
import hashlib,itertools,json,multiprocessing as mp,platform,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
import pilot
SEEDS=tuple(range(2026120810,2026120814)); TASKS=('memory','addition'); MODES=('base','fixed','random','random_matched','select')
STEPS=1500; BASE=2100; PERIOD=50; VAL=2026120820; OOD=2026120821
EDGES=tuple((i,j) for i in range(1,9) for j in range(i+2,9)); FIXED=(1,8,.5,None)
class Edge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a):ctx.save_for_backward(a);return torch.zeros_like(x)
    @staticmethod
    def backward(ctx,g):return g*ctx.saved_tensors[0],None
class Model(pilot.Model):
    def __init__(self,task):super().__init__('A',task=='memory','native')
    def forward(self,b,c=None):
        src,dst,start,bits,_=b
        x=torch.cat([self.src(src)+self.dst(dst)+self.role.weight[0],(self.src(start)+self.hop(bits)+self.role.weight[1])[:,None]],1);h=[x]
        for j,op in enumerate(self.ops,1):
            y=op(x,self.mask)
            if self.resid:y=y+x
            if c is not None and j==c[1]:
                i,_,a,s=c; mask=torch.full((pilot.WIDTH,),a,dtype=y.dtype) if s is None else torch.tensor(s,dtype=y.dtype)*a
                y=y+Edge.apply(h[i],mask)
            x=y;h.append(x)
        return self.head(self.norm(x[:,-1]))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def candidates(seed,step):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,773]));out=[None,FIXED]
    for k in range(4):
        i,j=EDGES[int(rng.integers(len(EDGES)))];out.append((i,j,float(rng.choice([.25,.5,1.])),None if k<2 else rng.choice([-1.,1.],size=pilot.WIDTH).tolist()))
    return out,int(rng.integers(len(out)))
def probe(t,s,k,kind):return pilot.sample(np.random.default_rng(np.random.SeedSequence([s,k,kind,4481])),32,t)
def state(opt,ps):return [{k:v.clone() if torch.is_tensor(v) else v for k,v in opt.state.get(p,{}).items()} for p in ps]
def equal(a,b):return all(x.keys()==y.keys() and all(torch.equal(v,y[k]) if torch.is_tensor(v) else v==y[k] for k,v in x.items()) for x,y in zip(a,b))
def simulate(m,opt,gs):
    ps=list(m.parameters()); qs=[nn.Parameter(p.detach().clone()) for p in ps];op=torch.optim.AdamW(qs,lr=opt.param_groups[0]['lr'],weight_decay=.01,foreach=False)
    for q,s,g in zip(qs,state(opt,ps),gs):
        if s:op.state[q]=s
        q.grad=g.detach().clone()
    torch.nn.utils.clip_grad_norm_(qs,1.);op.step()
    return {n:q.detach() for (n,p),q in zip(m.named_parameters(),qs)},state(op,qs)
@torch.no_grad()
def loss_at(m,w,b):return float(F.cross_entropy(functional_call(m,w,(b,)),b[-1]))
def search(m,opt,b,cal,hold,pool,idx,mode):
    ps=list(m.parameters());old=pilot.digest(ps);os=state(opt,ps);gg=[];ss=[];losses=[];ref=None
    for c in pool:
        z=m(b,c);loss=F.cross_entropy(z,b[-1]);g=torch.autograd.grad(loss,ps)
        if ref is None:ref=z.detach();train_loss=float(loss.detach())
        else:assert torch.equal(ref,z.detach())
        sim=simulate(m,opt,g);gg.append(g);ss.append(sim);losses.append(loss_at(m,sim[0],cal))
    chosen=int(np.argmin(losses)) if mode=='select' else idx
    hd=loss_at(m,ss[chosen][0],hold)-loss_at(m,ss[0][0],hold)
    assert pilot.digest(ps)==old and equal(os,state(opt,ps))
    return chosen,gg[chosen],ss[chosen],dict(pool=pool,chosen=chosen,random_index=idx,scores=losses,cal_delta=losses[chosen]-losses[0],hold_delta=hd,train_loss=train_loss)
def run(job):
    t,s,mode=job;path=Path('runs')/f'{t}_{s}_{mode}.json';torch.manual_seed(s);m=Model(t);ps=list(m.parameters());initial=pilot.digest(ps);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False)
    rng=np.random.default_rng(700000+s);val=pilot.sample(np.random.default_rng(VAL),512,t);ood=pilot.sample(np.random.default_rng(OOD),512,t,True) if t=='addition' else None
    h=hashlib.sha256();curve=[];events=[];c=FIXED if mode=='fixed' else None;sec=0.;search_sec=0.;bp=0;shadow=0;scoring=0;clips=0;prefix=None;wall=time.perf_counter();failure=None;done=0
    for k in range(1,(BASE if mode=='base' else STEPS)+1):
        b=pilot.sample(rng,pilot.BATCH,t);h.update(bytes.fromhex(pilot.digest(b)));opt.param_groups[0]['lr']=.001*min(1,k/30);opt.zero_grad(set_to_none=True);start=time.perf_counter();expected=None
        if (k-1)%PERIOD==0 and mode in ('random','random_matched','select'):
            pool,idx=candidates(s,k)
            if mode=='random':c=pool[idx];events.append(dict(step=k,chosen=idx,pool=pool))
            else:
                a=time.perf_counter();idx,g,expected,r=search(m,opt,b,probe(t,s,k,1),probe(t,s,k,2),pool,idx,mode);search_sec+=time.perf_counter()-a;c=pool[idx];events.append(dict(step=k,**r));bp+=len(pool);shadow+=len(pool);scoring+=len(pool)+2
        if expected is None:
            loss=F.cross_entropy(m(b,c),b[-1]);loss.backward();loss=float(loss.detach());bp+=1
        else:
            for p,v in zip(ps,g):p.grad=v.clone()
            loss=r['train_loss']
        gn=torch.nn.utils.clip_grad_norm_(ps,1.)
        if not np.isfinite(loss) or not torch.isfinite(gn):failure='nonfinite';break
        opt.step();done=k;clips+=int(gn>1)
        if expected is not None:
            assert all(torch.equal(p,expected[0][n]) for n,p in m.named_parameters()) and equal(expected[1],state(opt,ps));events[-1]['commit_equal']=True
        sec+=time.perf_counter()-start
        if k==STEPS:prefix=h.hexdigest();torch.save(m.state_dict(),path.with_suffix('.pt'))
        if k%100==0:curve.append(dict(step=k,val=pilot.evaluate(m,val),ood=pilot.evaluate(m,ood) if ood is not None else None,seconds=sec,bp=bp,shadow=shadow,scoring=scoring,clips=clips))
    if done>STEPS:torch.save(m.state_dict(),path.with_name(path.stem+'_extended.pt'))
    r=dict(task=t,seed=s,mode=mode,steps=done,failure=failure,params=sum(p.numel() for p in ps),initial=initial,stream1500=prefix,stream=h.hexdigest(),seconds=sec,search_seconds=search_sec,wall_seconds=time.perf_counter()-wall,curve=curve,events=events,weights_sha256=sha(path.with_suffix('.pt')) if path.with_suffix('.pt').exists() else None,extended_sha256=sha(path.with_name(path.stem+'_extended.pt')) if done>STEPS else None)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False)+'\n');tmp.replace(path);return r
def preflight():
    pilot.worker();rows=[]
    for t,s in itertools.product(TASKS,SEEDS):
        torch.manual_seed(s);m=Model(t);torch.manual_seed(s);ref=pilot.Model('A',t=='memory','native');b=probe(t,s,1,0);assert pilot.digest(m.parameters())==pilot.digest(ref.parameters()) and torch.equal(m(b),ref(b));op=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False);pool,idx=candidates(s,1);_,g,sim,_=search(m,op,b,probe(t,s,1,1),probe(t,s,1,2),pool,idx,'select')
        for p,v in zip(m.parameters(),g):p.grad=v.clone()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.);op.step();assert all(torch.equal(p,sim[0][n]) for n,p in m.named_parameters()) and equal(sim[1],state(op,list(m.parameters())))
        rows.append(dict(task=t,seed=s,forward_equal=True,simulation_equal=True))
    return rows
if __name__=='__main__':
    Path('runs').mkdir(exist_ok=False);jobs=list(itertools.product(TASKS,SEEDS,MODES));np.random.default_rng(9382).shuffle(jobs)
    lock=dict(base_commit='7bedc028e05cf78afe29b9e141f5891bd660fd7a',jobs=jobs,seeds=SEEDS,train_rng='700000+seed',val=VAL,ood=OOD,steps=STEPS,base_extended=BASE,period=PERIOD,pool='none, fixed 1->8 .5, 2 random identity and 2 signed diagonal edges, gains .25/.5/1; independent per-event RNG; hold 50 steps',selection='exact cloned AdamW with clip1/wd.01/warmup30/lr.001; choose min fresh 32-example calibration loss; diagnostic independent holdout32; matched random scores all but chooses random index; cheap random skips scoring; no Test',local={'memory':True,'addition':False},workers=4,threads=1,precision='CPU FP32 deterministic',batch=pilot.BATCH,width=pilot.WIDTH,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_limit=Path('/sys/fs/cgroup/memory.max').read_text().strip(),clock='not fixed',source_sha256=sha(__file__),pilot_sha256=sha('pilot.py'),criteria='exploratory 1500-step comparisons, extended base time comparison, matched random selection, diagnostic holdout; no confirmation PASS')
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();Path('preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',len(pf),flush=True);start=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['steps'],next((x for x in r['curve'] if x['step']==STEPS),None),flush=True)
    print('wall',time.perf_counter()-start,flush=True)
