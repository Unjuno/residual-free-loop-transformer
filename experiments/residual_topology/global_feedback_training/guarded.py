"""New-seed exploratory followup: exact-loss guarded block allocation of AdamW displacements.
No full interlayer reverse-mode in two-hop arms; standard BP arms explicitly controls.
"""
import argparse,hashlib,itertools,json,multiprocessing as mp,platform,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,residual_feedback as rf,fast_directional as fast
SEEDS=(2026121900,2026121901); VAL=2026121910; OOD=2026121911
MODES=('bp','two','two_diag','two_joint','bp_joint'); STEPS=1800; PERIOD=20
@torch.no_grad()
def assign(p,old,delta):
    for x,y,d in zip(p,old,delta):x.copy_(y+d)
@torch.no_grad()
def ce(m,b):return float(F.cross_entropy(m(b),b[-1]))
def norm(gs):return sum(float(g.double().square().sum()) for g in gs)**.5

def guarded_step(m,b,mode,opt,k,n,p,gr):
    opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.001*min(1,k/30)
    if mode.startswith('bp'):
        z=m(b);L=F.cross_entropy(z,b[-1]);L.backward();loss=float(L.detach());z=z.detach();lv=0;bp=1
    else:
        z,loss,gs,lv=rf.local(m,b,p,gr,2);bp=0
        for x,g in zip(p,gs):x.grad=g
    gn=float(torch.nn.utils.clip_grad_norm_(p,1.));assert np.isfinite(gn) and np.isfinite(loss)
    scored=mode in ('two_diag','two_joint','bp_joint') and (k-1)%PERIOD==0
    old=[x.detach().clone() for x in p] if scored else None
    opt.step();jvps=0;extra=0;event=None
    if scored:
        proposed=tuple(x.detach()-y for x,y in zip(p,old));r=norm(proposed);orig_loss=ce(m,b);extra+=1
        assign(p,old,tuple(torch.zeros_like(x) for x in p))
        D,ns=rf.basis_from_grads(tuple(-x for x in proposed),p,gr);assert len(D)==len(ns) and r>0
        bb,H,_,_=fast.directional(m,b,n,p,D,z);jvps=len(D)
        # Start at ordinary AdamW proposal, not normalized steepest descent.
        M=np.diag(np.diag(H)) if mode=='two_diag' else H
        a0=ns.copy();a=a0.copy();lip=max(float(np.linalg.eigvalsh(M)[-1]),1e-12)
        hist=[float(bb@a+.5*a@M@a)]
        for _ in range(16):
            a=a-(bb+M@a)/lip;a=a*min(1.,r/max(np.linalg.norm(a),1e-30));hist.append(float(bb@a+.5*a@M@a))
        assert max(np.diff(hist))<1e-8 and np.linalg.norm(a)<=r+1e-9
        delta=tuple(sum(float(ai)*d for ai,d in zip(a,ds)) for ds in zip(*D))
        assign(p,old,delta);cand_loss=ce(m,b);extra+=1
        accepted=cand_loss<orig_loss-1e-7
        if not accepted:assign(p,old,proposed)
        actual=norm(tuple(x.detach()-y for x,y in zip(p,old)))
        assert actual<=r+2e-5
        event=dict(step=k,accepted=accepted,ordinary_loss=orig_loss,candidate_loss=cand_loss,pre_loss=loss,actual_loss=cand_loss if accepted else orig_loss,proposal_norm=r,actual_norm=actual,coeff=a.tolist(),ordinary_coeff=a0.tolist(),quadratic=hist,jvps=jvps)
    return loss,gn,lv,bp,jvps,extra,event

def run(job):
    t,s,mode,out=job;path=Path(out)/f'{t}_{s}_{mode}.json';assert not path.exists();m,n,p,g=tf.setup(s);init=pilot.digest(p);rng=np.random.default_rng(700000+s);chain=hashlib.sha256();opt=torch.optim.AdamW(p,lr=.001,weight_decay=.01,foreach=False);v=pilot.sample(np.random.default_rng(VAL),512,t);o=pilot.sample(np.random.default_rng(OOD),512,t,True) if t=='addition' else None;curve=[];events=[];stepstats=[];lv=bp=jvps=extra=0;sec=0.;done=0;failure=None;start=time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1,STEPS+1):
                b=pilot.sample(rng,pilot.BATCH,t);chain.update(bytes.fromhex(pilot.digest(b)));ts=time.perf_counter();loss,gn,l,bp1,j,e,event=guarded_step(m,b,mode,opt,k,n,p,g);sec+=time.perf_counter()-ts;done=k;lv+=l;bp+=bp1;jvps+=j;extra+=e;stepstats.append([loss,gn,l,bp1,j,e]);
                if event is not None:events.append(event)
                if k in (100,300,600,900,1200,1500,1800):curve.append(dict(step=k,val=pilot.evaluate(m,v),ood=pilot.evaluate(m,o) if o is not None else None,seconds=sec))
        except (AssertionError,FloatingPointError,RuntimeError) as e:failure=repr(e)
    row=dict(task=t,seed=s,mode=mode,steps=done,failure=failure,initial=init,stream=chain.hexdigest(),params=sum(x.numel() for x in p),seconds=sec,wall_seconds=time.perf_counter()-start,local_vjps=lv,full_bp=bp,jvps=jvps,extra_forwards=extra,events=events,stepstats=stepstats,curve=curve);w=path.with_suffix('.pt');torch.save(m.state_dict(),w);row['weights_sha256']=tf.sha(w);path.write_text(json.dumps(row,allow_nan=False)+'\n');return row

def preflight():
    pilot.worker();rows=[]
    with sdpa_kernel(SDPBackend.MATH):
        for t in pilot.TASKS:
            m,n,p,g=tf.setup(SEEDS[0]);b=pilot.sample(np.random.default_rng(123),16,t);o=torch.optim.AdamW(p,lr=.001,weight_decay=.01,foreach=False)
            for k in range(1,3):
                _,_,lv,bp,j,e,r=guarded_step(m,b,'two_joint',o,k,n,p,g)
                if r:
                    assert abs(ce(m,b)-r['actual_loss'])<1e-6
                    assert r['actual_loss']<=r['ordinary_loss']+1e-6
                    rows.append(dict(task=t,**r))
    return rows
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=False);jobs=[(t,s,m,str(out)) for t,s,m in itertools.product(pilot.TASKS,SEEDS,MODES)];np.random.default_rng(2026121912).shuffle(jobs)
    lock=dict(jobs=jobs,steps=STEPS,period=PERIOD,seed=SEEDS,val=VAL,ood=OOD,train_rng='700000+seed',sources={f:tf.sha(f) for f in ('pilot.py','train_feedback.py','fast_directional.py','residual_feedback.py','guarded.py')},policy='new paired discovery seeds; all standard forward residual, AdamW .001 wd.01 clip1 warmup30; two-hop local residual adjoints vs full BP; scored every20 steps, 16 projected quadratic iterations starting at actual proposal, norm <= proposal, accept if same train batch CE lower by >1e-7; preserve AdamW moments even if displacement altered; diagonal/full Gram same JVP and two extra forwards; no Test or calibration set',workers=a.workers,threads=1,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),backend='CPU FP32 math SDPA, Gram FP64',clock='uncontrolled',analysis='all cells, final accuracy and cost; exploratory, no independent superiority claim')
    (out/'protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();(out/'preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',len(pf),flush=True);start=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['steps'],r['curve'][-1] if r['curve'] else None,r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
