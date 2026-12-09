"""Residual-path-aware local feedback, exploratory followup.
Full BP absent from candidate updates; local VJPs and residual-only prefix sums.
"""
import argparse,hashlib,itertools,json,multiprocessing as mp,time,platform
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,fast_directional as fast
MODES=('skip_adamw','one_adamw','two_adamw','one_first10','one_joint10')

def local(m,b,p,gr,order):
    # independent local graphs, with no activation edge from a layer to its predecessor
    inp=tf.embed(m,b);x=inp.detach();hs=[];us=[]
    for op in m.ops:
        h=x.detach().requires_grad_(True);u=op(h,m.mask);hs.append(h);us.append(u);x=h.detach()+u.detach()
    h=x.detach().requires_grad_(True);z=m.head(m.norm(h[:,-1]));loss=F.cross_entropy(z,b[-1]);q,*head=torch.autograd.grad(loss,(h,*(p[i] for i in gr[-1])));adj=[q]*9
    # k simultaneous local derivative rounds; suffix addition propagates identity paths.
    # In round k, all VJPs consume adjoints from round k-1.
    for _ in range(order):
        vs=[torch.autograd.grad(u,h,grad_outputs=adj[j+1],retain_graph=True)[0] for j,(u,h) in enumerate(zip(us,hs))]
        new=[None]*9;new[-1]=q
        for j in range(7,-1,-1):new[j]=new[j+1]+vs[j]
        adj=new
    gs=[None]*len(p);gg=torch.autograd.grad(inp,tuple(p[i] for i in gr[0]),grad_outputs=adj[0]);
    for i,g in zip(gr[0],gg):gs[i]=g.detach()
    for j,u in enumerate(us):
        gg=torch.autograd.grad(u,tuple(p[i] for i in gr[j+1]),grad_outputs=adj[j+1]);
        for i,g in zip(gr[j+1],gg):gs[i]=g.detach()
    for i,g in zip(gr[-1],head):gs[i]=g.detach()
    assert all(g is not None for g in gs)
    return z.detach(),float(loss.detach()),tuple(gs),10+8*order

def basis_from_grads(gs,p,gr):
    basis=[];ns=[]
    for ids in gr:
        norm=sum(float(gs[i].double().square().sum()) for i in ids)**.5
        if norm<=1e-30:continue
        full=[torch.zeros_like(v) for v in p]
        for i in ids:full[i]=-gs[i]/norm
        basis.append(tuple(full));ns.append(norm)
    return basis,np.array(ns)

def preflight():
    pilot.worker();out=[]
    with sdpa_kernel(SDPBackend.MATH):
        for task in pilot.TASKS:
            m,n,p,gr=tf.setup(tf.SEEDS[0]);b=pilot.sample(np.random.default_rng(100),16,task);z=m(b);g=torch.autograd.grad(F.cross_entropy(z,b[-1]),p);G=torch.cat([x.double().flatten() for x in g]);rows=[]
            for k in (0,1,2,4,8):
                zz,loss,gg,c=local(m,b,p,gr,k);assert torch.equal(z,zz);v=torch.cat([x.double().flatten() for x in gg]);rel=float((v-G).norm()/G.norm());cos=float((v@G)/(v.norm()*G.norm()));rows.append(dict(order=k,relative_error=rel,cosine=cos,local_vjps=c));
                if k==8:assert rel<2e-5
            out.append(dict(task=task,forward_equal=True,rows=rows))
    return out

def step(m,b,mode,opt,k,n,p,gr,radius):
    order=0 if mode=='skip_adamw' else 2 if mode=='two_adamw' else 1;z,loss,gs,c=local(m,b,p,gr,order);gn=sum(float(g.double().square().sum()) for g in gs)**.5;assert np.isfinite(gn) and np.isfinite(loss);r=radius*min(1,k/30);coeff=None;pred=None;loop_gain=None;jvps=0;disp=None
    # All modes use the same AdamW hyperparameters and local feedback gradient.
    # On scored steps, optimize the actual proposed AdamW displacement in the
    # block basis, keep moments, restore old weights, then apply filtered step.
    scored=mode in ('one_first10','one_joint10') and (k-1)%10==0
    old=[x.detach().clone() for x in p] if scored else None
    opt.zero_grad(set_to_none=True)
    for x,g in zip(p,gs):x.grad=g
    torch.nn.utils.clip_grad_norm_(p,1.);opt.param_groups[0]['lr']=.001*min(1,k/30);opt.step()
    if scored:
        proposed=tuple(x.detach()-y for x,y in zip(p,old));r=sum(float(x.double().square().sum()) for x in proposed)**.5
        with torch.no_grad():
            for x,y in zip(p,old):x.copy_(y)
        D,ns=basis_from_grads(tuple(-x for x in proposed),p,gr);bb,H,st,T=fast.directional(m,b,n,p,D,z);jvps=len(D)
        if mode=='one_first10':a=tf.unit(-bb,r)
        else:
            a,hist=tf.solve(bb,H,r);assert max(np.diff(hist))<1e-8;loop_gain=hist[0]-hist[-1]
        coeff=a.tolist();pred=float(bb@a+.5*a@H@a);disp=float(np.linalg.norm(a));assert disp<=r+1e-8 and np.isfinite(a).all()
        with torch.no_grad():
            for x,ds in zip(p,zip(*D)):
                for ai,d in zip(a,ds):
                    if ai!=0:x.add_(d,alpha=float(ai))
        actual=sum(float((x.detach()-y).double().square().sum()) for x,y in zip(p,old))**.5
        assert actual<=r+2e-5
    return dict(loss=loss,grad_norm=gn,jvps=jvps,local_vjps=c,pred=pred,loop_gain=loop_gain,nominal_displacement=disp,coeff=coeff)

def run(job):
    t,s,mode,steps,radius,rank,out=job;path=Path(out)/f'{t}_{s}_{mode}_r{rank}.json';assert not path.exists();m,n,p,g=tf.setup(s);init=pilot.digest(p);rng=np.random.default_rng(700000+s);h=hashlib.sha256();opt=torch.optim.AdamW(p,lr=.001,weight_decay=.01,foreach=False);v=pilot.sample(np.random.default_rng(tf.VAL),512,t);o=pilot.sample(np.random.default_rng(tf.OOD),512,t,True) if t=='addition' else None;sec=0.;curve=[];stats=[];done=0;failure=None;jvps=locals_=0;start=time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1,steps+1):
                b=pilot.sample(rng,pilot.BATCH,t);h.update(bytes.fromhex(pilot.digest(b)));check=k in (1,100,300,600,900,1200,1500,1800,steps);old=[x.detach().clone() for x in p] if check else None;ts=time.perf_counter();r=step(m,b,mode,opt,k,n,p,g,radius);sec+=time.perf_counter()-ts;done=k;jvps+=r['jvps'];locals_+=r['local_vjps'];stats.append(r)
                if check:
                    with torch.no_grad():r['actual_displacement']=sum(float((x-y).double().square().sum()) for x,y in zip(p,old))**.5;r['same_batch_delta']=float(F.cross_entropy(m(b),b[-1]))-r['loss']
                    curve.append(dict(step=k,val=pilot.evaluate(m,v),ood=pilot.evaluate(m,o) if o is not None else None,seconds=sec,jvps=jvps,local_vjps=locals_))
        except (AssertionError,FloatingPointError) as e:failure=repr(e)
    row=dict(task=t,seed=s,mode=mode,rank=rank,radius=radius,steps=done,requested=steps,failure=failure,initial=init,stream=h.hexdigest(),params=sum(x.numel() for x in p),seconds=sec,wall_seconds=time.perf_counter()-start,jvps=jvps,local_vjps=locals_,curve=curve,step_metrics=stats);w=path.with_suffix('.pt');torch.save(m.state_dict(),w);row['weights_sha256']=tf.sha(w);path.write_text(json.dumps(row,allow_nan=False)+'\n');return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--seeds',type=int,default=2);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--modes',nargs='+',default=MODES);a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=False);jobs=[(t,s,m,a.steps,tf.RADIUS,1,str(out)) for t,s,m in itertools.product(pilot.TASKS,tf.SEEDS[:a.seeds],a.modes)];np.random.default_rng(2026121818).shuffle(jobs)
    lock=dict(jobs=jobs,source_sha256={f:tf.sha(f) for f in ('pilot.py','train_feedback.py','fast_directional.py','residual_feedback.py')},selection='followup after initial primary outcomes; same seeds/data/validation, not independent confirmation',method='all standard forward residual; local independent graphs; broadcast exact readout adjoint, k=0/1/2 nonlinear VJP rounds, prefix/suffix additions for identity paths; all AdamW .001 warmup30 clip1 wd.01; one_first10 and one_joint10 score every tenth proposed AdamW block displacement via analytic JVP, restore old weights, retain moments, apply first-order or joint within same-state proposal norm; other steps unmodified one-hop AdamW; no full chain BP except preflight',seed=tf.SEEDS[:a.seeds],train_rng='700000+seed',val=tf.VAL,ood=tf.OOD,steps=a.steps,workers=a.workers,threads=1,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),backend='CPU math SDPA FP32, Gram FP64; clock uncontrolled',test='not generated')
    (out/'protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();(out/'preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',pf,flush=True);start=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['steps'],r['curve'][-1] if r['curve'] else None,r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
