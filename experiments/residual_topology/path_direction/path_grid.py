"""Path-degree expansion x calibration split. Validation-only paired exploration."""
import hashlib,itertools,json,multiprocessing as mp,platform,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,residual_feedback as rf,fast_directional as fast
BASE='de2460ed9487f0fe4ac45a29049431e65dc04541'
SEEDS={'addition':tuple(range(2026122400,2026122404)),'memory':tuple(range(2026122400,2026122402))}
MODES=('bp','two','two_mix','three_event','same1','cal1','same2','cal2')
STEPS=1800;PERIOD=30;VAL=2026122410;OOD=2026122411
SCORING=('same1','cal1','same2','cal2')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(ds):return sum(float(x.double().square().sum()) for x in ds)**.5
@torch.no_grad()
def restore(ps,ws):
    for p,w in zip(ps,ws):p.copy_(w)
@torch.no_grad()
def ce(m,b):return float(F.cross_entropy(m(b),b[-1]))
def sample(t,s,k,kind):return pilot.sample(np.random.default_rng(np.random.SeedSequence([s,k,kind,2412])),pilot.BATCH,t)

def expanded(m,b,ps,gr):
    """Same degree<=2 adjoint as rf.local, and degree-3 correction via extra local VJPs."""
    inp=tf.embed(m,b);x=inp.detach();hs=[];us=[]
    for op in m.ops:
        h=x.detach().requires_grad_(True);u=op(h,m.mask);hs.append(h);us.append(u);x=h.detach()+u.detach()
    h=x.detach().requires_grad_(True);z=m.head(m.norm(h[:,-1]));loss=F.cross_entropy(z,b[-1]);q,*head=torch.autograd.grad(loss,(h,*(ps[i] for i in gr[-1])));adj=[q]*9
    for _ in range(3):
        prev=adj;vs=[torch.autograd.grad(u,h,grad_outputs=prev[j+1],retain_graph=True)[0] for j,(u,h) in enumerate(zip(us,hs))];adj=[None]*9;adj[-1]=q
        for j in range(7,-1,-1):adj[j]=adj[j+1]+vs[j]
    g2=[None]*len(ps);corr=[torch.zeros_like(p) for p in ps]
    for j,(u,ids) in enumerate(zip([inp]+us,gr[:-1])):
        v=torch.autograd.grad(u,tuple(ps[i] for i in ids),grad_outputs=prev[j],retain_graph=True)
        c=torch.autograd.grad(u,tuple(ps[i] for i in ids),grad_outputs=adj[j]-prev[j])
        for i,a,d in zip(ids,v,c):g2[i]=a.detach();corr[i]=d.detach()
    for i,v in zip(gr[-1],head):g2[i]=v.detach()
    return z.detach(),float(loss.detach()),tuple(g2),tuple(corr),43

def basis(d,corr,ps,gr,opt):
    # Directions are orthonormal across blocks. Second direction is missing degree-3 gradient,
    # preconditioned by current AdamW second moment, orthogonalized to actual displacement.
    D=[];a0=[];labels=[]
    for j,ids in enumerate(gr):
        x=torch.cat([d[i].flatten() for i in ids]).double();n=float(x.norm())
        if n<=1e-30:continue
        e=x/n
        def append(v,a,label):
            out=[torch.zeros_like(p) for p in ps]
            for i,u in zip(ids,v.float().split([ps[i].numel() for i in ids])):out[i]=u.reshape_as(ps[i])
            D.append(tuple(out));a0.append(a);labels.append(label)
        append(e,n,[j,0])
        if corr is not None:
            vv=[]
            for i in ids:
                state=opt.state[ps[i]];den=(state['exp_avg_sq'].double()/(1-.999**float(state['step']))).sqrt()+1e-8
                vv.append((-corr[i].double()/den).flatten())
            v=torch.cat(vv);n0=float(v.norm());v=v-(v@e)*e;nv=float(v.norm())
            if nv>1e-9*max(n0,1e-30):append(v/nv,0.,[j,1])
    return D,np.array(a0),labels

def solve(b,H,a0,r):
    a=a0.copy();lip=max(float(np.linalg.eigvalsh(H)[-1]),1e-12);hist=[float(b@a+.5*a@H@a)]
    for _ in range(16):
        a-= (b+H@a)/lip;a*=min(1.,r/max(np.linalg.norm(a),1e-30));hist.append(float(b@a+.5*a@H@a))
    assert max(np.diff(hist))<1e-8
    return a,hist

def step(m,n,ps,gr,opt,t,s,k,b,mode,force_reject=False):
    opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.001*min(1,k/30);event=(k-1)%PERIOD==0;scored=event and mode in SCORING;cal=sample(t,s,k,1) if event and mode in SCORING+('two_mix',) else None;hold=sample(t,s,k,2) if scored else None
    corr=None;lv=bp=extra=jvp=0;evt=None
    if mode=='bp':
        zz=m(b);loss=F.cross_entropy(zz,b[-1]);loss.backward();z=zz.detach();l=float(loss.detach());bp=1
    else:
        if scored and mode.endswith('2'):z,l,gs,corr,lv=expanded(m,b,ps,gr)
        else:z,l,gs,lv=rf.local(m,b,ps,gr,3 if event and mode=='three_event' else 2)
        if event and mode=='two_mix':
            _,_,gcal,c=rf.local(m,cal,ps,gr,2);lv+=c;gs=tuple((x+y)*.5 for x,y in zip(gs,gcal))
        for p,g in zip(ps,gs):p.grad=g
    gn=float(torch.nn.utils.clip_grad_norm_(ps,1.));assert np.isfinite(l) and np.isfinite(gn)
    old=[p.detach().clone() for p in ps] if scored else None;opt.step()
    if scored:
        exact=[p.detach().clone() for p in ps];d=tuple(w-v for w,v in zip(exact,old));r=norm(d);assert r>0
        batches=(b,cal,hold);base=[ce(m,x) for x in batches];extra+=3;restore(ps,old)
        with torch.no_grad():zc=m(cal);extra+=1
        D,a0,labels=basis(d,corr,ps,gr,opt);jvp=len(D);assert abs(np.linalg.norm(a0)-r)<1e-8
        bb,H,_,_=fast.directional(m,cal if mode.startswith('cal') else b,n,ps,D,zc if mode.startswith('cal') else z)
        a,hist=solve(bb,H,a0,r);delta=tuple(sum(float(c)*v for c,v in zip(a,ds)) for ds in zip(*D));ws=[v+u for v,u in zip(old,delta)];restore(ps,ws);cand=[ce(m,x) for x in batches];extra+=3
        ix=int(mode.startswith('cal'));accepted=cand[ix]<base[ix]-1e-7 and not force_reject
        if not accepted:restore(ps,exact);assert all(torch.equal(p,w) for p,w in zip(ps,exact))
        actual=norm(tuple(p.detach()-w for p,w in zip(ps,old)));assert actual<=r+2e-5
        evt=dict(step=k,accepted=bool(accepted),score_index=ix,original=base,candidate=cand,coeff=a.tolist(),a0=a0.tolist(),labels=labels,quad=hist,norm_before=r,norm_after=actual,cal_sha=pilot.digest(cal),hold_sha=pilot.digest(hold),jvps=jvp,extra_forwards=extra)
    return l,gn,lv,bp,jvp,extra,evt, None if cal is None else pilot.digest(cal)

def run(job):
    t,s,mode=job;p=Path('runs')/f'{t}_{s}_{mode}.json';assert not p.exists();m,n,ps,gr=tf.setup(s);init=pilot.digest(ps);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);rng=np.random.default_rng(700000+s);chain=hashlib.sha256();v=pilot.sample(np.random.default_rng(VAL),512,t);o=pilot.sample(np.random.default_rng(OOD),512,t,True) if t=='addition' else None;curve=[];events=[];cal_hashes=[];trace=[];done=lv=bp=jv=extra=0;seconds=0.;failure=None;wall=time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1,STEPS+1):
                b=pilot.sample(rng,pilot.BATCH,t);chain.update(bytes.fromhex(pilot.digest(b)));st=time.perf_counter();l,gn,a,bb,j,e,evt,ch=step(m,n,ps,gr,opt,t,s,k,b,mode);seconds+=time.perf_counter()-st;done=k;lv+=a;bp+=bb;jv+=j;extra+=e;trace.append([l,gn]);
                if evt is not None:events.append(evt)
                if ch is not None:cal_hashes.append([k,ch])
                if k%300==0:curve.append(dict(step=k,val=pilot.evaluate(m,v),ood=pilot.evaluate(m,o) if o is not None else None,seconds=seconds))
        except (AssertionError,RuntimeError,FloatingPointError) as e:failure=repr(e)
    w=p.with_suffix('.pt');torch.save(m.state_dict(),w);row=dict(task=t,seed=s,mode=mode,steps=done,failure=failure,params=sum(x.numel() for x in ps),initial=init,stream=chain.hexdigest(),seconds=seconds,wall_seconds=time.perf_counter()-wall,local_vjps=lv,bp=bp,jvps=jv,extra_forwards=extra,events=events,cal_hashes=cal_hashes,trace=trace,curve=curve,weights_sha256=sha(w));p.write_text(json.dumps(row,allow_nan=False)+'\n');return row

def preflight():
    pilot.worker();rows=[]
    with sdpa_kernel(SDPBackend.MATH):
        for t in pilot.TASKS:
            s=SEEDS[t][0];m,n,ps,gr=tf.setup(s);b=sample(t,s,0,3);z,l,g2,c,lv=expanded(m,b,ps,gr);zz,_,g,_=rf.local(m,b,ps,gr,2);zzz,_,g3,_=rf.local(m,b,ps,gr,3);assert torch.equal(z,zz) and torch.equal(z,zzz);assert all(torch.equal(x,y) for x,y in zip(g2,g));err=norm(tuple(x+y-v for x,y,v in zip(g2,c,g3)))/max(norm(g3),1e-30);assert err<2e-6
            for mode in SCORING:
                m,n,ps,gr=tf.setup(s);ref,rn,rps,rgr=tf.setup(s);o=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);ro=torch.optim.AdamW(rps,lr=.001,weight_decay=.01,foreach=False)
                *_,event,ch=step(m,n,ps,gr,o,t,s,1,b,mode,force_reject=True);step(ref,rn,rps,rgr,ro,t,s,1,b,'two');assert all(torch.equal(x,y) for x,y in zip(ps,rps));assert all(torch.equal(o.state[x][key],ro.state[y][key]) for x,y in zip(ps,rps) for key in o.state[x]);assert ce(m,b)==event['original'][0];rows.append(dict(task=t,mode=mode,degree3_relative_error=err,forced_reject_weights_optimizer_exact=True,directions=event['jvps']))
    return rows
if __name__=='__main__':
    Path('runs').mkdir(exist_ok=False);jobs=[(t,s,m) for t,seeds in SEEDS.items() for s in seeds for m in MODES];np.random.default_rng(241209).shuffle(jobs)
    lock=dict(base_commit=BASE,jobs=jobs,seeds=SEEDS,modes=MODES,steps=STEPS,period=PERIOD,val=VAL,ood=OOD,train_rng='700000+seed',cal_hold_rng='SeedSequence([seed,step,kind,2412]), kind1 cal,2 hold',policy='All standard residual forward, AdamW .001 warmup30 clip1 wd.01. BP and two baseline. two_mix average two-hop gradients with cal on event. three_event order3 instead of2 at event. same/cal x rank1/2 factorial: basis actual block proposal, rank2 adds orthogonal AdamW-second-moment-preconditioned degree3 correction; 16 GGN projected iterations; same or independent ID cal CE score and guard; hold and alternate batch diagnostic only; exact snapshot restore on rejection, retain AdamW state. Score every30 starting1. Fixed full training and no Test. Equal main updates not equal FLOPs; report all conditions, seed-paired descriptive comparisons, no confirmatory adoption.',sources={f:sha(f) for f in ('pilot.py','train_feedback.py','fast_directional.py','residual_feedback.py','path_grid.py')},python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),backend='CPU FP32 math SDPA, FP64 Gram/orthogonalization, deterministic',batch=pilot.BATCH,width=pilot.WIDTH,workers=4,threads=1,clock='not fixed/measured')
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();Path('preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',pf,flush=True);st=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,row in enumerate(pool.imap_unordered(run,jobs),1):print(i,len(jobs),row['task'],row['seed'],row['mode'],row['steps'],row['failure'],row['curve'][-1] if row['curve'] else None,flush=True)
    print('wall',time.perf_counter()-st,flush=True)
