"""Actual truncated-adjoint training (separate exploratory protocol, validation only).
Independent implementation of residual closure; no real parallel hardware claim.
"""
import hashlib,itertools,json,multiprocessing as mp,statistics as st,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import pilot
SEEDS=list(range(2026120750,2026120753)); STEPS=1500; VAL=2026120753; OOD=2026120754; TOPS=('B','D'); MODES=('native','k2','k4')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def flat(gs):return torch.cat([g.detach().reshape(-1) for g in gs])

def adjoint(m,b,k):
    src,dst,start,bits,target=b
    embed=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1)
    hs=[embed.detach()]; inputs=[]; outputs=[]
    for i,op in enumerate(m.ops,1):
        x=hs[-1].detach().requires_grad_(True);z=op(x,m.mask);inputs.append(x);outputs.append(z)
        with torch.no_grad():
            h=z.detach()
            if m.resid:h=h+hs[-1]
            for s,t in m.edges:
                if t==i:h=h+pilot.ALPHA*hs[s]
            hs.append(h)
    last=hs[-1].detach().requires_grad_(True); logits=m.head(m.norm(last[:,-1]));loss=F.cross_entropy(logits,target)
    ep=list(m.src.parameters())+list(m.dst.parameters())+list(m.role.parameters())+list(m.hop.parameters());op=list(m.ops.parameters());end=list(m.norm.parameters())+list(m.head.parameters())
    assert [id(p) for p in m.parameters()]==[id(p) for p in ep+op+end]
    b8,*end_g=torch.autograd.grad(loss,[last]+end);direct=[torch.zeros_like(b8) for _ in range(8)]+[b8]
    def closure(a):
        v=list(a)
        for j in range(8,0,-1):
            if m.resid:v[j-1]=v[j-1]+v[j]
            for s,t in m.edges:
                if t==j:v[s]=v[s]+pilot.ALPHA*v[j]
        return v
    v=closure(direct)
    for _ in range(k-1):
        u=torch.autograd.grad(outputs,inputs,grad_outputs=v[1:],retain_graph=True)
        v=closure([direct[i]+u[i] for i in range(8)]+[b8])
    g=list(torch.autograd.grad(embed,ep,grad_outputs=v[0]))+list(torch.autograd.grad(outputs,op,grad_outputs=v[1:]))+end_g
    return logits.detach(),loss.detach(),g

def preflight():
    pilot.worker();rows=[]
    for seed,top in itertools.product(SEEDS,TOPS):
        torch.manual_seed(seed);m=pilot.Model(top,False,'native');b=pilot.sample(np.random.default_rng(700000+seed),pilot.BATCH,'addition');z,g,_=pilot.grad(m,b,'native')
        for k in (1,2,3,4,8,9):
            zz,loss,gs=adjoint(m,b,k);gg=flat(gs);assert torch.equal(z,zz);rel=float((g-gg).norm()/g.norm().clamp_min(1e-30));co=float(F.cosine_similarity(g,gg,dim=0))
            if k==9:assert rel<2e-5,rel
            rows.append(dict(seed=seed,top=top,k=k,relative_error=rel,cosine=co,logits_equal=True))
    return rows

def run(job):
    seed,top,mode=job;path=Path('truncated_runs')/f'{seed}_{top}_{mode}.json';assert not path.exists();torch.manual_seed(seed);m=pilot.Model(top,False,'native');init=pilot.digest(m.parameters());rng=np.random.default_rng(700000+seed);chain=hashlib.sha256();val=pilot.sample(np.random.default_rng(VAL),512,'addition');ood=pilot.sample(np.random.default_rng(OOD),512,'addition',True)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False);curve=[];diag=[];sec=0.;updates=0;failure=None;clips=0
    for step in range(1,STEPS+1):
        b=pilot.sample(rng,pilot.BATCH,'addition');chain.update(bytes.fromhex(pilot.digest(b)));opt.param_groups[0]['lr']=.001*min(1,step/30);old=exact=None
        if step in (1,300,750,1500):
            _,exact,_=pilot.grad(m,b,'native');old=flat(m.parameters()).clone()
        opt.zero_grad(set_to_none=True);start=time.perf_counter()
        if mode=='native':z=m(b);loss=F.cross_entropy(z,b[-1]);loss.backward()
        else:
            z,loss,g=adjoint(m,b,int(mode[1:]));
            for p,gg in zip(m.parameters(),g):p.grad=gg
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):failure='nonfinite';break
        if exact is not None:cos=float(F.cosine_similarity(exact,flat(p.grad for p in m.parameters()),dim=0))
        opt.step();sec+=time.perf_counter()-start;updates=step;clips+=int(norm>1)
        if exact is not None:
            d=flat(m.parameters()).double()-old.double();g=exact.double()
            with torch.no_grad():after=float(F.cross_entropy(m(b),b[-1]))
            diag.append(dict(step=step,grad_cos=cos,actual_descent_dot=float(-g@d),loss_delta=after-float(loss.detach())))
        if step%100==0:curve.append(dict(step=step,train_seconds=sec,val=pilot.evaluate(m,val),ood_val=pilot.evaluate(m,ood),train_batch_loss=float(loss.detach())))
    row=dict(seed=seed,top=top,mode=mode,updates=updates,failure=failure,params=sum(p.numel() for p in m.parameters()),initial_sha256=init,stream_sha256=chain.hexdigest(),train_seconds=sec,clip_count=clips,curve=curve,diagnostics=diag,local_input_vjp_passes_per_update=1 if mode=='native' else int(mode[1:])-1,parameter_vjp_passes_per_update=1,passes_fused=(mode=='native'))
    if not failure:
        row['val']=curve[-1]['val'];row['ood_val']=curve[-1]['ood_val'];torch.save(m.state_dict(),path.with_suffix('.pt'));row['weights_sha256']=sha(path.with_suffix('.pt'))
    path.write_text(json.dumps(row,allow_nan=False)+'\n');return row

def main():
    out=Path('truncated_runs');out.mkdir(exist_ok=False);jobs=list(itertools.product(SEEDS,TOPS,MODES));protocol=dict(jobs=jobs,steps=STEPS,task='addition',local_residual=False,seed=SEEDS,train_rng='700000+seed',val_seed=VAL,ood_val_seed=OOD,val_n=512,source_sha256=sha(__file__),pilot_sha256=sha('pilot.py'),workers=4,threads=1,precision='CPU FP32 deterministic',selection='fixed B/D based on prior 576-case diagnostic, not on confirmation Test',test='not generated',cost='input VJP passes and parameter VJP passes separately; native fuses both, no FLOP equivalence or real parallel claim')
    Path('truncated_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');pf=preflight();Path('truncated_preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',len(pf),'k9 max',max(r['relative_error'] for r in pf if r['k']==9),flush=True);start=time.perf_counter();rows=[]
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):rows.append(r);print(i,len(jobs),r['seed'],r['top'],r['mode'],r.get('val'),r.get('ood_val'),r['train_seconds'],flush=True)
    for seed,top in itertools.product(SEEDS,TOPS):
        g=[r for r in rows if (r['seed'],r['top'])==(seed,top)];assert len(g)==3 and len({(r['initial_sha256'],r['stream_sha256'],r['params']) for r in g})==1
    for r in rows:assert r['updates']==STEPS and not r['failure'] and r['weights_sha256']==sha(out/f"{r['seed']}_{r['top']}_{r['mode']}.pt")
    result=[]
    for top,mode in itertools.product(TOPS,MODES):
        g=sorted([r for r in rows if (r['top'],r['mode'])==(top,mode)],key=lambda r:r['seed']);d=[x for r in g for x in r['diagnostics']];result.append(dict(top=top,mode=mode,seed=SEEDS,id_correct=[r['val'][0] for r in g],ood_correct=[r['ood_val'][0] for r in g],id_mean=st.mean(r['val'][0]/5.12 for r in g),ood_mean=st.mean(r['ood_val'][0]/5.12 for r in g),time_median=st.median(r['train_seconds'] for r in g),time_range=[min(r['train_seconds'] for r in g),max(r['train_seconds'] for r in g)],gradient_cos_median=st.median(x['grad_cos'] for x in d),actual_loss_increase=sum(x['loss_delta']>0 for x in d)))
    audit=dict(planned=len(jobs),completed=len(rows),updates=sum(r['updates'] for r in rows),matched=True,verified_weights=len(rows),preflight_cases=len(pf),max_exact_relative_error=max(r['relative_error'] for r in pf if r['k']==9),test_evaluated=0,seconds=time.perf_counter()-start,summary=result)
    Path('truncated_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit,flush=True)
if __name__=='__main__':main()
