"""Historical phase-mean and online EMA feedback reuse; guarded block updates, no Test."""
import hashlib,itertools,json,multiprocessing as mp,platform,time,zipfile,sys
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,residual_feedback as rf,fast_directional as fast
SEEDS=(2026122000,2026122001,2026122002);VAL=2026122010;OOD=2026122011;STEPS=1800
MODES=('bp','two','teacher','reuse','offline','permuted');PERIOD=20;TEACH=100;PHASE=300;EMA=.5
PRIOR=Path('../global_feedback_train_20261208_full.zip')

def fit():
    start=time.perf_counter();out={};inputs={}
    with zipfile.ZipFile(PRIOR) as z:
        manifest=json.loads(z.read('SHA256SUMS.json'))
        for t in pilot.TASKS:
            bins=[[] for _ in range(6)]
            for s in (2026121900,2026121901):
                key=f'guarded/{t}_{s}_two_joint.json';raw=z.read(key);h=hashlib.sha256(raw).hexdigest();assert h==manifest[key];inputs[key]=h
                r=json.loads(raw);assert r['steps']==STEPS and r['failure'] is None and len(r['events'])==90
                for e in r['events']:
                    a=np.asarray(e['coeff']);b=np.asarray(e['ordinary_coeff']);assert a.shape==b.shape==(10,) and (b>0).all();bins[(e['step']-1)//PHASE].append(np.clip(a/b,-2,2) if e['accepted'] else np.ones(10))
            assert all(len(b)==30 for b in bins);out[t]=[np.mean(b,axis=0).tolist() for b in bins]
    return dict(gains=out,inputs=inputs,source_archive_sha256=tf.sha(PRIOR),fit_seconds=time.perf_counter()-start,events=360,rule='clipped accepted ratios; rejected identity; mean by task/300-step phase; no validation/Test labels')

@torch.no_grad()
def restore(ps,ws):
    for p,w in zip(ps,ws):p.copy_(w)
@torch.no_grad()
def loss(m,b):return float(F.cross_entropy(m(b),b[-1]))
def norms(ds,gr):return np.asarray([sum(float(ds[i].double().square().sum()) for i in ids)**.5 for ids in gr])
def filtered(old,d,gr,gain):
    ns=norms(d,gr);r=np.linalg.norm(ns);sc=gain*min(1.,r/max(np.linalg.norm(ns*gain),1e-30));ws=list(old)
    for k,ids in enumerate(gr):
        for i in ids:ws[i]=old[i]+d[i]*float(sc[k])
    return ws,sc,ns

def teacher(m,b,n,ps,gr,z,d):
    D,ns=rf.basis_from_grads(tuple(-x for x in d),ps,gr);assert len(D)==10 and (ns>0).all();r=np.linalg.norm(ns);bb,H,_,_=fast.directional(m,b,n,ps,D,z);a=ns.copy();lip=max(float(np.linalg.eigvalsh(H)[-1]),1e-12);hist=[float(bb@a+.5*a@H@a)]
    for _ in range(16):
        a=a-(bb+H@a)/lip;a*=min(1.,r/max(np.linalg.norm(a),1e-30));hist.append(float(bb@a+.5*a@H@a))
    assert max(np.diff(hist))<1e-8;return a/ns,hist

def step(m,b,t,k,mode,opt,n,ps,gr,cache,fitted,force_reject=False):
    opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.001*min(1.,k/30)
    if mode=='bp':
        z=m(b);l=F.cross_entropy(z,b[-1]);l.backward();z=z.detach();l=float(l.detach());lv=0;bp=1
    else:
        z,l,gs,lv=rf.local(m,b,ps,gr,2);bp=0
        for p,g in zip(ps,gs):p.grad=g
    gn=float(torch.nn.utils.clip_grad_norm_(ps,1.));assert np.isfinite(l) and np.isfinite(gn)
    teach=mode in ('teacher','reuse') and (k-1)%TEACH==0;scored=teach or (mode in ('reuse','offline','permuted') and (k-1)%PERIOD==0)
    old=[p.detach().clone() for p in ps] if scored else None;opt.step();event=None
    if scored:
        exact=[p.detach().clone() for p in ps];d=tuple(w-v for w,v in zip(exact,old));base=loss(m,b);restore(ps,old);hist=None
        if teach:gain,hist=teacher(m,b,n,ps,gr,z,d)
        elif mode=='reuse':gain=cache.copy()
        else:
            gain=np.asarray(fitted[t][(k-1)//PHASE]);gain=gain[::-1].copy() if mode=='permuted' else gain
        ws,sc,ns=filtered(old,d,gr,gain);restore(ps,ws);cand=loss(m,b);accept=(cand<base-1e-7) and not force_reject
        if not accept:restore(ps,exact);assert all(torch.equal(p,w) for p,w in zip(ps,exact))
        if teach and mode=='reuse':cache=(1-EMA)*cache+EMA*(np.clip(sc,-2,2) if accept else np.ones(10))
        actual=norms(tuple(p.detach()-w for p,w in zip(ps,old)),gr);assert np.linalg.norm(actual)<=np.linalg.norm(ns)+2e-5
        event=dict(step=k,teacher=teach,accepted=bool(accept),base_loss=base,candidate_loss=cand,pre_loss=l,actual_loss=cand if accept else base,ratio=gain.tolist(),applied=sc.tolist(),cache=cache.tolist(),norm_before=float(np.linalg.norm(ns)),norm_after=float(np.linalg.norm(actual)),quadratic=hist,jvps=10 if teach else 0,extra_forwards=2)
    return l,gn,lv,bp,cache,event

def run(job):
    t,s,mode=job;path=Path('runs')/f'{t}_{s}_{mode}.json';assert not path.exists();m,n,ps,gr=tf.setup(s);init=pilot.digest(ps);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);rng=np.random.default_rng(700000+s);h=hashlib.sha256();v=pilot.sample(np.random.default_rng(VAL),512,t);o=pilot.sample(np.random.default_rng(OOD),512,t,True) if t=='addition' else None;fitted=json.loads(Path('fitted.json').read_text())['gains'];cache=np.ones(10);curve=[];events=[];trace=[];lv=bp=jvps=extra=0;seconds=0.;done=0;failure=None;wall=time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            for k in range(1,STEPS+1):
                b=pilot.sample(rng,pilot.BATCH,t);h.update(bytes.fromhex(pilot.digest(b)));st=time.perf_counter();l,gn,lc,bc,cache,e=step(m,b,t,k,mode,opt,n,ps,gr,cache,fitted);seconds+=time.perf_counter()-st;done=k;lv+=lc;bp+=bc;trace.append([l,gn])
                if e is not None:events.append(e);jvps+=e['jvps'];extra+=2
                if k%300==0:curve.append(dict(step=k,val=pilot.evaluate(m,v),ood=pilot.evaluate(m,o) if o is not None else None,seconds=seconds,jvps=jvps,extra_forwards=extra))
        except (RuntimeError,AssertionError,FloatingPointError) as e:failure=repr(e)
    w=path.with_suffix('.pt');torch.save(m.state_dict(),w);r=dict(task=t,seed=s,mode=mode,steps=done,failure=failure,params=sum(p.numel() for p in ps),initial=init,stream=h.hexdigest(),seconds=seconds,wall_seconds=time.perf_counter()-wall,local_vjps=lv,bp=bp,jvps=jvps,extra_forwards=extra,events=events,curve=curve,trace=trace,weights_sha256=tf.sha(w));path.write_text(json.dumps(r,allow_nan=False)+'\n');return r

def preflight():
    pilot.worker();f=json.loads(Path('fitted.json').read_text())['gains'];rows=[]
    with sdpa_kernel(SDPBackend.MATH):
        for t,mode in itertools.product(pilot.TASKS,('teacher','reuse','offline','permuted')):
            m,n,ps,gr=tf.setup(SEEDS[0]);ref,rn,rps,rgr=tf.setup(SEEDS[0]);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);ro=torch.optim.AdamW(rps,lr=.001,weight_decay=.01,foreach=False);b=pilot.sample(np.random.default_rng(9),16,t)
            _,_,_,_,cache,e=step(m,b,t,1,mode,opt,n,ps,gr,np.ones(10),f,force_reject=True);step(ref,b,t,1,'two',ro,rn,rps,rgr,np.ones(10),f)
            assert all(torch.equal(p,q) for p,q in zip(ps,rps));assert all(torch.equal(opt.state[p][key],ro.state[q][key]) for p,q in zip(ps,rps) for key in opt.state[p]);assert loss(m,b)==e['actual_loss'];rows.append(dict(task=t,mode=mode,forced_rejection_weights_exact=True,optimizer_exact=True))
    return rows

def main():
    out=Path('runs');out.mkdir(exist_ok=True);lock=Path('protocol.json');jobs=list(itertools.product(pilot.TASKS,SEEDS,MODES));np.random.default_rng(2026122012).shuffle(jobs)
    if not lock.exists():
        assert not list(out.glob('*'));fitted=fit();Path('fitted.json').write_text(json.dumps(fitted,indent=2)+'\n');p=dict(jobs=jobs,steps=STEPS,val=VAL,ood=OOD,train_rng='700000+seed',base_commit='82e4493bdce371f5e7c571bf17a459bf33c57ec1',period=PERIOD,teacher_period=TEACH,phase=PHASE,ema=EMA,gain_clip=[-2,2],fit_sha256=tf.sha('fitted.json'),source_sha256={f:tf.sha(f) for f in ('pilot.py','train_feedback.py','fast_directional.py','residual_feedback.py','reuse.py')},backend='CPU FP32 math SDPA; Gram FP64; one thread/worker',workers=4,clock='uncontrolled',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),test='not generated',decision='exploratory paired validation, no confirmation PASS; equal main updates; count VJP/JVP/extra forwards; exact restore; AdamW moments retained even if filtered displacement accepted; same training batch guard; no early pruning')
        lock.write_text(json.dumps(p,indent=2)+'\n');Path('preflight.json').write_text(json.dumps(preflight(),indent=2)+'\n')
    p=json.loads(lock.read_text());assert [list(j) for j in jobs]==p['jobs'] and p['fit_sha256']==tf.sha('fitted.json') and all(tf.sha(f)==h for f,h in p['source_sha256'].items());assert len(json.loads(Path('preflight.json').read_text()))==8
    pending=[j for j in jobs if not (out/f'{j[0]}_{j[1]}_{j[2]}.json').exists()][:int(sys.argv[1])];print('chunk',len(pending),flush=True)
    if not pending:return
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for r in pool.imap_unordered(run,pending):print(r['task'],r['seed'],r['mode'],r['steps'],r['failure'],r['curve'][-1] if r['curve'] else None,flush=True)
if __name__=='__main__':main()
