"""Global layer-feedback allocation: actual updates, no full BP in candidates.
Validation-only exploratory study, common model and data. CPU math SDPA.
"""
import argparse, hashlib, itertools, json, multiprocessing as mp, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call, jvp, vmap
from torch.nn.attention import sdpa_kernel, SDPBackend
import pilot
import fast_directional as fast
SEEDS=(2026121800,2026121801,2026121802)
VAL=2026121810; OOD=2026121811
MODES=('adamw','bp_norm','dfa','strength','first','diag','joint')
RADIUS=.1

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def embed(m,b):
    src,dst,start,bits,_=b
    return torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1)

def groups(m):
    names,pars=zip(*m.named_parameters())
    gr=[[i for i,n in enumerate(names) if n.startswith(('src.','dst.','role.','hop.'))]]+[[i for i,n in enumerate(names) if n.startswith(f'ops.{j}.')] for j in range(8)]+[[i for i,n in enumerate(names) if n.startswith(('norm.','head.'))]]
    assert sorted(sum(gr,[]))==list(range(len(pars)))
    return names,pars,gr

def matrices(seed,rank=1):
    rng=np.random.default_rng(np.random.SeedSequence([seed,912873]));return torch.from_numpy(rng.normal(size=(rank,9,16,pilot.WIDTH)).astype('float32'))/4

def local_basis(m,b,names,pars,gr,B):
    # Detached boundaries: each local VJP traverses just one sublayer/embedding/readout.
    x=embed(m,b); outputs=[x]
    for op in m.ops:
        h=x.detach();u=op(h,m.mask);outputs.append(u);x=h+u.detach()
    z=m.head(m.norm(x[:,-1].detach()));loss=F.cross_entropy(z,b[-1]);err=(z.detach().softmax(-1)-F.one_hot(b[-1],16))/len(b[-1]);basis=[];norms=[]
    for j,ids in enumerate(gr):
        if j==9:g=torch.autograd.grad(loss,tuple(pars[i] for i in ids)); gs=[g]
        else:
            u=outputs[j];gs=[]
            for rank in range(len(B)):
                # Query receives direct feedback; data tokens also receive broadcast feedback,
                # scaled so their combined squared norm equals query squared norm.
                q=err@B[rank,j];fb=torch.cat([q[:,None,:].expand(-1,16,-1)/4,q[:,None,:]],1)
                gs.append(torch.autograd.grad(u,tuple(pars[i] for i in ids),grad_outputs=fb,retain_graph=rank+1<len(B)))
        local=[]
        for g in gs:
            d=torch.cat([-v.detach().flatten() for v in g]);orig=float(d.double().norm());
            for v in local:d=d-(d@v)*v
            norm=float(d.double().norm())
            if norm<=1e-10*max(orig,1e-30):continue
            d=d/norm;local.append(d);parts=d.split([pars[i].numel() for i in ids]);full=[torch.zeros_like(p) for p in pars]
            for i,v in zip(ids,parts):full[i]=v.reshape_as(pars[i])
            basis.append(tuple(full));norms.append(orig)
    assert basis
    return z.detach(),float(loss.detach()),basis,np.array(norms,dtype=np.float64)

def directional(m,b,names,pars,basis,z):
    ps=tuple(p.detach() for p in pars);ds=tuple(torch.stack(x) for x in zip(*basis))
    def f(*p):return functional_call(m,dict(zip(names,p)),(b,))
    def one(*d):return jvp(f,ps,d)[1]
    # Batch all directions via forward AD. This computes JVPs, not reverse-mode gradients.
    with torch.no_grad():T=vmap(one)(*ds).permute(1,2,0).double();p=z.double().softmax(-1);e=p-F.one_hot(b[-1],16);bb=(T*e[...,None]).sum((0,1)).numpy()/len(p);E=T-(p[...,None]*T).sum(1,keepdim=True);A=(p.sqrt()[...,None]*E).reshape(-1,len(basis)).numpy();H=A.T@A/len(p);strength=T.square().sum((0,1)).sqrt().numpy()
    return bb,H,strength,T

def unit(v,r):return v*(r/max(np.linalg.norm(v),1e-30))

def solve(b,H,r,n=16):
    L=max(float(np.linalg.eigvalsh(H)[-1]),1e-12);a=unit(-b,r);hist=[float(b@a+.5*a@H@a)]
    # Start with first-order direction. Projected iterations optimize all coefficients jointly.
    for _ in range(n):
        a=a-(b+H@a)/L;a=a*min(1.,r/max(np.linalg.norm(a),1e-30));hist.append(float(b@a+.5*a@H@a))
    return a,hist

def choose(mode,b,H,strength,norms,r):
    if mode=='dfa':return unit(norms,r),None
    if mode=='strength':return unit(strength,r),None
    if mode=='first':return unit(-b,r),None
    return solve(b,np.diag(np.diag(H)) if mode=='diag' else H,r)

def step(m,b,mode,opt,step_id,B,names,pars,gr,radius):
    r=radius*min(1,step_id/30);gn=0.;loss=0.;jvps=0;locals_=0;pred=None;loopgap=None;disp=None;coeff=None
    if mode in ('adamw','bp_norm'):
        m.zero_grad(set_to_none=True);z=m(b);l=F.cross_entropy(z,b[-1]);l.backward();loss=float(l.detach());gn=float(torch.nn.utils.clip_grad_norm_(pars,1.) if mode=='adamw' else torch.sqrt(sum(p.grad.double().square().sum() for p in pars)));assert np.isfinite(gn) and np.isfinite(loss)
        if mode=='adamw':
            opt.param_groups[0]['lr']=.001*min(1,step_id/30);opt.step()
        else:
            with torch.no_grad():
                for p in pars:p.add_(p.grad,alpha=-r/max(gn,1e-30))
            disp=r if gn>0 else 0.
    else:
        z,loss,basis,norms=local_basis(m,b,names,pars,gr,B);locals_=len(basis);gn=float(np.linalg.norm(norms));bb=H=strength=None
        if mode!='dfa':bb,H,strength,_=fast.directional(m,b,names,pars,basis,z);jvps=len(basis)
        a,hist=choose(mode,bb,H,strength,norms,r);coeff=a.tolist();disp=float(np.linalg.norm(a));assert disp<=r+1e-8 and np.isfinite(a).all() and np.isfinite(loss)
        if hist is not None:
            assert max(np.diff(hist))<1e-8;loopgap=hist[0]-hist[-1]
        if bb is not None:pred=float(bb@a+.5*a@H@a)
        with torch.no_grad():
            for p,ds in zip(pars,zip(*basis)):
                for c,d in zip(a,ds):
                    if c!=0:p.add_(d,alpha=float(c))
    return dict(loss=loss,grad_norm=gn,jvps=jvps,local_vjps=locals_,pred=pred,loop_gain=loopgap,nominal_displacement=disp,coeff=coeff)

def setup(seed):
    torch.manual_seed(seed);m=pilot.Model('A',True,'native');names,pars,gr=groups(m);return m,names,pars,gr

def preflight():
    pilot.worker();rows=[]
    with sdpa_kernel(SDPBackend.MATH):
        for t,rank in itertools.product(pilot.TASKS,(1,2)):
            m,n,p,g=setup(SEEDS[0]);b=pilot.sample(np.random.default_rng(100),16,t);B=matrices(SEEDS[0],rank);z,loss,D,ns=local_basis(m,b,n,p,g,B);zz=m(b);assert torch.equal(z,zz);bb,H,strength,T=directional(m,b,n,p,D,z);true=torch.autograd.grad(F.cross_entropy(zz,b[-1]),p);ref=np.array([sum(float((a.double()*q.double()).sum()) for a,q in zip(true,d)) for d in D]);err=float(np.max(np.abs(bb-ref)));assert err<2e-6;G=np.array([[sum(float((x.double()*y.double()).sum()) for x,y in zip(a,b)) for b in D] for a in D]);orth=float(np.max(np.abs(G-np.eye(len(D)))));assert orth<2e-6
            fb,fh,fs,ft=fast.directional(m,b,n,p,D,z);fast_err=float((ft-T).norm()/T.norm());fast_abs=float(np.max(np.abs(fb-ref)));assert fast_err<3e-6 and fast_abs<3e-6
            a,hist=solve(bb,H,RADIUS);assert np.linalg.norm(a)<=RADIUS+1e-10 and max(np.diff(hist))<1e-10
            rows.append(dict(task=t,rank=rank,forward_equal=True,fast_relative_jvp_error=fast_err,fast_directional_error=fast_abs,groups=len(g),directions=len(D),max_directional_error=err,max_gram_error=orth,min_H_eig=float(np.linalg.eigvalsh(H)[0]),loop_gain=hist[0]-hist[-1]))
    return rows

def run(job):
    t,seed,mode,steps,radius,rank,out=job;path=Path(out)/f'{t}_{seed}_{mode}_r{rank}.json';assert not path.exists();m,n,p,g=setup(seed);init=pilot.digest(p);B=matrices(seed,rank);rng=np.random.default_rng(700000+seed);h=hashlib.sha256();opt=torch.optim.AdamW(p,lr=.001,weight_decay=.01,foreach=False) if mode=='adamw' else None;v=pilot.sample(np.random.default_rng(VAL),512,t);o=pilot.sample(np.random.default_rng(OOD),512,t,True) if t=='addition' else None
    sec=0.;curve=[];stats=[];done=0;failure=None;jvps=locals_=0;start=time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1,steps+1):
                b=pilot.sample(rng,pilot.BATCH,t);h.update(bytes.fromhex(pilot.digest(b)));check=k in (1,100,300,600,900,1200,1500,1800,steps);old=[x.detach().clone() for x in p] if check else None;st=time.perf_counter();r=step(m,b,mode,opt,k,B,n,p,g,radius);sec+=time.perf_counter()-st;done=k;jvps+=r['jvps'];locals_+=r['local_vjps'];stats.append(r)
                if check:
                    with torch.no_grad():
                        r['actual_displacement']=sum(float((x-y).double().square().sum()) for x,y in zip(p,old))**.5;r['same_batch_delta']=float(F.cross_entropy(m(b),b[-1]))-r['loss']
                    if mode!='adamw':assert r['actual_displacement']<=radius*min(1,k/30)+2e-5
                    curve.append(dict(step=k,val=pilot.evaluate(m,v),ood=pilot.evaluate(m,o) if o is not None else None,seconds=sec,jvps=jvps,local_vjps=locals_))
        except (AssertionError,FloatingPointError) as e:failure=repr(e)
    row=dict(task=t,seed=seed,mode=mode,rank=rank,radius=radius,steps=done,requested=steps,failure=failure,initial=init,stream=h.hexdigest(),params=sum(x.numel() for x in p),seconds=sec,wall_seconds=time.perf_counter()-start,jvps=jvps,local_vjps=locals_,curve=curve,step_metrics=stats)
    w=path.with_suffix('.pt');torch.save(m.state_dict(),w);row['weights_sha256']=sha(w);path.write_text(json.dumps(row,allow_nan=False)+'\n');return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--seeds',type=int,default=2);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--modes',nargs='+',default=MODES);ap.add_argument('--rank',type=int,default=1);ap.add_argument('--radius',type=float,default=RADIUS);a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=False);jobs=[(t,s,m,a.steps,a.radius,a.rank,str(out)) for t,s,m in itertools.product(pilot.TASKS,SEEDS[:a.seeds],a.modes)];np.random.default_rng(2026121809).shuffle(jobs);lock=dict(base_commit='80c80cd25c4848ee52af22701eb86ad540ff8e3e',jobs=jobs,source_sha256={f:sha(f) for f in ('pilot.py','train_feedback.py','fast_directional.py')},seed=SEEDS[:a.seeds],train_rng='700000+seed',val=VAL,ood=OOD,steps=a.steps,rank=a.rank,radius=a.radius,method='AdamW baseline .001 wd .01 clip1; all other modes normalized direct parameter displacement radius with warmup30, no weight decay; local VJP candidate from fixed direct feedback query + broadcast data, exact local readout, per-group normalized/Gram-Schmidt rank; JVP on same training batch; joint projected quadratic iterations16; no full BP candidate path',backend='CPU FP32 math SDPA deterministic; Gram FP64, analytic batched JVP audited vs torch.func and BP',workers=a.workers,threads=1,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),clock='not fixed/measured',test='not generated',selection='exploratory; report all cells, no confirmation claim; equal retained updates not equal FLOPs')
    (out/'protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();(out/'preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',pf,flush=True);start=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['steps'],r['curve'][-1] if r['curve'] else None,r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
