"""Virtual edge diagnostics on archived baseline weights; no training/Test.
Run: python virtual_scan.py --prior path/to/extracted/residual_confirmation_20261207 --out fresh_directory
Resume completed contexts using same protocol.
"""
import argparse, hashlib, itertools, json, math, platform, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from scipy.stats import spearmanr
EDGES=[(i,j) for i in range(1,9) for j in range(i+2,9)]
SEEDS=list(range(2026120730,2026120740))
PROBE_SEEDS=(2026120790,2026120791,2026120792)
BATCHES=(32,64,64)
ALPHAS=(.01,.5); BETA=.5; RADIUS=.01

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def flat(gs,params):return torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten() for g,p in zip(gs,params)])
def fwd(m,b,edge=None,a=0.,surrogate=False):
    src,dst,start,bits,_=b
    x=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1); hs=[x]
    for j,op in enumerate(m.ops,1):
        y=op(x,m.mask)
        if m.resid:y=y+x
        if edge and edge[1]==j:
            h=hs[edge[0]]
            y=y+a*(h-h.detach() if surrogate else h)
        hs.append(y);x=y
    return m.head(m.norm(x[:,-1])),hs

def gradients(m,b):
    z,hs=fwd(m,b); L=F.cross_entropy(z,b[-1]); params=list(m.parameters())
    gs=torch.autograd.grad(L,params+hs[1:],retain_graph=True,allow_unused=True)
    return z,L,hs,flat(gs[:len(params)],params),[x.detach() for x in gs[len(params):]]

def corr(a,b):
    if np.std(a)<1e-18 or np.std(b)<1e-18:return None
    r=float(spearmanr(a,b).statistic);return r if math.isfinite(r) else None

@torch.no_grad()
def forward_loss(m,b,edge=None,a=0.):return float(F.cross_entropy(fwd(m,b,edge,a)[0],b[-1]))

@torch.no_grad()
def virtual_loss(m,b,d):
    new={};at=0
    for n,p in m.named_parameters():
        new[n]=p+d[at:at+p.numel()].view_as(p);at+=p.numel()
    assert at==d.numel()
    z=functional_call(m,new,(b,));return float(F.cross_entropy(z,b[-1]))

def normalized(g):return -RADIUS*g/g.norm().clamp_min(1e-30)

def one(task,seed,stage,prior,pilot):
    torch.manual_seed(seed);m=pilot.Model('A',task=='memory','native');params=list(m.parameters());cell='A' if task=='memory' else 'A0'
    weight=prior/'runs'/f'{task}_{seed}_{cell}.pt';rec=json.loads(weight.with_suffix('.json').read_text());assert pilot.digest(params)==rec['initial_sha256'];assert sha(weight)==rec['weights_sha256']
    if stage=='final':m.load_state_dict(torch.load(weight,weights_only=True))
    saved=pilot.digest(params); batches=[pilot.sample(np.random.default_rng(s),n,task) for s,n in zip(PROBE_SEEDS,BATCHES)];bt,bv,bh=batches
    zt,lt,ht,gt,dt=gradients(m,bt);zv,lv,hv,gv,dv=gradients(m,bv)
    assert torch.equal(zt.detach(),m(bt).detach());assert torch.equal(zv.detach(),m(bv).detach())
    lv=float(lv.detach());lh=forward_loss(m,bh);base_d=normalized(gt);base_v=virtual_loss(m,bv,base_d);base_h=virtual_loss(m,bh,base_d)
    rows=[]
    for i,j in EDGES:
        slope=float((hv[i].detach().double()*dv[j-1].double()).sum());fv={str(a):forward_loss(m,bv,(i,j),a)-lv for a in ALPHAS};fh={str(a):forward_loss(m,bh,(i,j),a)-lh for a in ALPHAS}
        q=flat(torch.autograd.grad(ht[i],params,grad_outputs=dt[j-1],retain_graph=True,allow_unused=True),params)
        g=gt+BETA*q;d=normalized(g);pred=float(gv.double()@(d-base_d).double());actual=virtual_loss(m,bv,d)-base_v;hold=virtual_loss(m,bh,d)-base_h
        z,_=fwd(m,bt,(i,j),BETA,True);assert torch.equal(z.detach(),zt.detach())
        gg=flat(torch.autograd.grad(F.cross_entropy(z,bt[-1]),params,allow_unused=True),params)
        rel=float((g-gg).double().norm()/gg.double().norm().clamp_min(1e-30));assert rel<1e-4,(task,seed,stage,i,j,rel)
        rows.append(dict(edge=[i,j],forward_slope=slope,forward_cal=fv,forward_hold=fh,backward_pred=pred,backward_cal=actual,backward_hold=hold,backward_norm_ratio=float(g.norm()/gt.norm().clamp_min(1e-30)),gradient_relative_error=rel))
    assert pilot.digest(params)==saved
    out=dict(task=task,seed=seed,stage=stage,initial_hash=rec['initial_sha256'],weight_hash=rec['weights_sha256'] if stage=='final' else None,base_cal_loss=lv,base_hold_loss=lh,base_sgd_cal=base_v-lv,base_sgd_hold=base_h-lh,rows=rows)
    for a in ALPHAS:
        k=str(a);sel=min(rows,key=lambda r:r['forward_slope']);out[f'forward_{k}']=dict(rho=corr([r['forward_slope'] for r in rows],[r['forward_cal'][k] for r in rows]),top=sel['edge'],selected_cal=sel['forward_cal'][k],selected_hold=sel['forward_hold'][k],mean_hold=float(np.mean([r['forward_hold'][k] for r in rows])),oracle_cal=min(r['forward_cal'][k] for r in rows))
    sel=min(rows,key=lambda r:r['backward_pred']);sel2=min(rows,key=lambda r:r['backward_cal']);out['backward']=dict(rho=corr([r['backward_pred'] for r in rows],[r['backward_cal'] for r in rows]),top=sel['edge'],selected_cal=sel['backward_cal'],selected_hold=sel['backward_hold'],mean_hold=float(np.mean([r['backward_hold'] for r in rows])),oracle_cal=sel2['backward_cal'],cal_oracle_hold=sel2['backward_hold'])
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=40);a=p.parse_args();prior=Path(a.prior).resolve();out=Path(a.out);out.mkdir(exist_ok=True);sys.path.insert(0,str(prior));import pilot
    pilot.worker();torch.set_num_interop_threads(1)
    protocol=dict(tasks=['memory','addition'],local_residual={'memory':True,'addition':False},seeds=SEEDS,stages=['initial','final'],edges=EDGES,probe_seeds=PROBE_SEEDS,batches=BATCHES,forward_coefficients=ALPHAS,backward_coefficient=BETA,virtual_sgd_radius=RADIUS,selection='min calibration linear score across 21 edges; separate diagnostic holdout; no Test or actual parameter updates',source_sha256=sha(__file__),pilot_sha256=sha(prior/'pilot.py'),torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),cpu=next(l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),threads=1,clock='not fixed/measured')
    lock=out/'protocol.json';s=json.dumps(protocol,indent=2)+'\n'
    if lock.exists():assert lock.read_text()==s
    else:lock.write_text(s)
    start=time.perf_counter();results=[];todo=0
    for task,seed,stage in itertools.product(protocol['tasks'],SEEDS,protocol['stages']):
        path=out/f'{task}_{seed}_{stage}.json'
        if path.exists():r=json.loads(path.read_text())
        elif todo<a.limit:
            r=one(task,seed,stage,prior,pilot);path.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');todo+=1;print(task,seed,stage,round(r['forward_0.01']['rho'] or 0,3),round(r['backward']['rho'] or 0,3),flush=True)
        else:continue
        results.append(r)
    groups=[]
    for task,stage in itertools.product(protocol['tasks'],protocol['stages']):
        for mode in ('forward_0.01','forward_0.5','backward'):
            g=[r[mode] for r in results if (r['task'],r['stage'])==(task,stage)];rho=[r['rho'] for r in g if r['rho'] is not None]
            if g:groups.append(dict(task=task,stage=stage,mode=mode,n=len(g),rho_n=len(rho),rho_median=float(np.median(rho)) if rho else None,hold_better_than_base=sum(r['selected_hold']<0 for r in g),hold_better_than_mean_candidate=sum(r['selected_hold']<r['mean_hold'] for r in g),median_hold_delta=float(np.median([r['selected_hold'] for r in g])),median_mean_candidate_delta=float(np.median([r['mean_hold'] for r in g]))))
    summary=dict(contexts=len(results),edges_per_context=len(EDGES),single_edge_cases=len(results)*len(EDGES),forward_exact_evaluations=len(results)*len(EDGES)*len(ALPHAS)*2,backward_explicit_checks=len(results)*len(EDGES),virtual_candidate_evaluations=len(results)*len(EDGES)*2,max_backward_relative_error=max((r['gradient_relative_error'] for c in results for r in c['rows']),default=0),actual_training_updates=0,test_evaluated=0,seconds_this_invocation=time.perf_counter()-start,groups=groups)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
