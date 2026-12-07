"""Frozen Transformer diagnostic: local feedback + forward-mode JVP, global subspace trust-region.
No training or Test. Full BP only for a separate reference/audit.
"""
import hashlib,itertools,json,time,platform,statistics as st
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.func import functional_call,jvp
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot
SEEDS=(2026121600,2026121601,2026121602)
FEEDBACK=(41,42,43,44); RADIUS=(.01,.1)
PROBE=(2026121690,2026121691,2026121692)
PRIOR=Path('/mnt/data/selective_residual_20261207')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def solve(b,H,r):
    # Convex trust region in orthonormal direction basis. Symmetric PSD eigensystem.
    w,V=np.linalg.eigh((H+H.T)/2);w=np.maximum(w,0);q=V.T@b
    def f(l):return -q/np.maximum(w+l,1e-15)
    x=f(0.)
    if np.linalg.norm(x)<=r:return V@x,0.
    lo=0.;hi=max(np.linalg.norm(b)/r,1e-12)
    for _ in range(80):
        mid=(lo+hi)/2
        if np.linalg.norm(f(mid))>r:lo=mid
        else:hi=mid
    return V@f(hi),hi

def unit(x,r):return x*r/max(np.linalg.norm(x),1e-30)
def main():
    pilot.worker();torch.set_num_interop_threads(1)
    lock=dict(source_sha256=sha(__file__),pilot_sha256=sha('pilot.py'),prior=str(PRIOR),seeds=SEEDS,feedback_seeds=FEEDBACK,tasks=pilot.TASKS,stages=['initial','final'],radii=RADIUS,probe_seeds=PROBE,batches=[16,32,64],basis='8 disjoint parameter blocks: one unit local VJP direction per attention/MLP, fixed random direct feedback from output error to query position; embeddings/head excluded',evaluation='generate directions on train-like batch; solve on calibration; measure on separate holdout; true BP for audit and reference only',backend='CPU math SDPA, FP32, Gram/trust solve FP64',test='not generated',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')))
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');rows=[];start=time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
      for t,s,stage in itertools.product(pilot.TASKS,SEEDS,('initial','final')):
        torch.manual_seed(s);m=pilot.Model('A',True,'native');w=PRIOR/'runs'/f'{t}_{s}_standard.pt';rec=json.loads(w.with_suffix('.json').read_text());assert rec['initial']==pilot.digest(m.parameters()) and rec['weights_sha256']==sha(w)
        if stage=='final':m.load_state_dict(torch.load(w,weights_only=True))
        orig=pilot.digest(m.parameters()); names,pars=zip(*m.named_parameters());ps=tuple(p.detach() for p in pars); groups=[[i for i,n in enumerate(names) if n.startswith(f'ops.{j}.')] for j in range(8)];assert len(set(sum(groups,[])))==sum(map(len,groups))
        bt,bc,bh=[pilot.sample(np.random.default_rng(k),n,t) for k,n in zip(PROBE,(16,32,64))]
        def f(p,b):return functional_call(m,dict(zip(names,p)),(b,))
        with torch.no_grad():
            src,dst,q,bits,_=bt;x=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(q)+m.hop(bits)+m.role.weight[1])[:,None]],1);hs=[]
            for op in m.ops:hs.append(x);x=x+op(x,m.mask)
            zt=m.head(m.norm(x[:,-1]));error=zt.softmax(-1)-F.one_hot(bt[-1],16)
            zc=f(ps,bc);pc=zc.softmax(-1).double();ec=pc-F.one_hot(bc[-1],16);lc=float(F.cross_entropy(zc,bc[-1]));lh=float(F.cross_entropy(f(ps,bh),bh[-1]))
        # Separate full reverse-mode references, never used in local-feedback basis or coefficients.
        gcal=torch.autograd.grad(F.cross_entropy(m(bc),bc[-1]),pars);gtrain=torch.autograd.grad(F.cross_entropy(m(bt),bt[-1]),pars)
        mask=set(sum(groups,[]));gp=tuple(-g.detach() if i in mask else torch.zeros_like(g) for i,g in enumerate(gtrain));gn=sum(float(g.double().square().sum()) for g in gp)**.5
        for fs in FEEDBACK:
            rng=np.random.default_rng(fs);basis=[]
            for j,inds in enumerate(groups):
                u=m.ops[j](hs[j].detach(),m.mask);B=torch.from_numpy(rng.normal(size=(16,pilot.WIDTH)).astype('float32'))/4
                a=torch.zeros_like(u);a[:,-1]=error@B
                local=torch.autograd.grad(u,tuple(pars[i] for i in inds),grad_outputs=a)
                norm=sum(float(g.double().square().sum()) for g in local)**.5;assert norm>1e-20
                d=[torch.zeros_like(p) for p in ps]
                for i,g in zip(inds,local):d[i]=-g.detach()/norm
                basis.append(tuple(d))
            tangents=[];audit=[]
            for d in basis:
                zz,tan=jvp(lambda *p:f(p,bc),ps,d);assert torch.equal(zz,zc) or torch.allclose(zz,zc,atol=2e-6,rtol=2e-6)
                tangents.append(tan.detach().double());audit.append(sum(float((a.double()*b.double()).sum()) for a,b in zip(gcal,d)))
            T=torch.stack(tangents,-1);b=(T*ec[...,None]).sum((0,1)).numpy()/len(pc)
            E=T-(pc[...,None]*T).sum(1,keepdim=True);A=(pc.sqrt()[...,None]*E).reshape(-1,8).numpy();H=A.T@A/len(pc);strength=T.square().sum((0,1)).sqrt().numpy()
            err=float(np.max(np.abs(b-np.array(audit))));assert err<1e-5,(t,s,stage,fs,err)
            for r in RADIUS:
                c,lam=solve(b,H,r);assert np.linalg.norm(c)<=r+1e-10
                # Projected gradient loop in coefficient space, NOT repeated adjoint amplification.
                aa=np.zeros(8);lr=1/max(np.linalg.eigvalsh(H)[-1],1e-12);qhist=[0.]
                for k in range(16):
                    aa=aa-lr*(b+H@aa);aa=aa*min(1.,r/max(np.linalg.norm(aa),1e-30));qhist.append(float(b@aa+.5*aa@H@aa))
                assert max(np.diff(qhist))<1e-10
                def metric(d,coeff=None):
                    with torch.no_grad():
                        p=tuple(a+b for a,b in zip(ps,d));cc=float(F.cross_entropy(f(p,bc),bc[-1]))-lc;hh=float(F.cross_entropy(f(p,bh),bh[-1]))-lh
                    return dict(cal_delta=cc,hold_delta=hh,norm=sum(float(x.double().square().sum()) for x in d)**.5,coeff=None if coeff is None else coeff.tolist(),predicted=None if coeff is None else float(b@coeff+.5*coeff@H@coeff))
                methods={}
                for name,a in [('uniform',unit(np.ones(8),r)),('strength',unit(strength,r)),('first_order',unit(-b,r)),('joint',c),('loop16',aa)]:
                    d=tuple(sum(float(a[j])*basis[j][i] for j in range(8)) for i in range(len(ps)));methods[name]=metric(d,a)
                methods['bp_reference']=metric(tuple(g*(r/max(gn,1e-30)) for g in gp))
                rows.append(dict(task=t,seed=s,stage=stage,feedback_seed=fs,radius=r,base_cal=lc,base_hold=lh,b=b.tolist(),H=H.tolist(),strength=strength.tolist(),jvp_reverse_error=err,lambda_dual=lam,loop_quadratic=qhist,methods=methods))
        assert pilot.digest(m.parameters())==orig
        print(t,s,stage,'completed',len(rows),flush=True)
    Path('raw.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');summary=[]
    for t,stage,r in itertools.product(pilot.TASKS,('initial','final'),RADIUS):
        g=[x for x in rows if (x['task'],x['stage'],x['radius'])==(t,stage,r)]
        for name in g[0]['methods']:
            a=[x['methods'][name] for x in g];summary.append(dict(task=t,stage=stage,radius=r,method=name,n=len(a),cal_improved=sum(x['cal_delta']<0 for x in a),hold_improved=sum(x['hold_delta']<0 for x in a),cal_median=st.median(x['cal_delta'] for x in a),hold_median=st.median(x['hold_delta'] for x in a),hold_mean=st.mean(x['hold_delta'] for x in a)))
    audit=dict(states=12,feedback_contexts=48,radius_cases=len(rows),jvp_calls=48*8,max_jvp_reverse_error=max(x['jvp_reverse_error'] for x in rows),actual_training_updates=0,test_evaluated=0,seconds=time.perf_counter()-start,summary=summary)
    Path('summary.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n');print(json.dumps(audit,indent=2),flush=True)
if __name__=='__main__':main()
