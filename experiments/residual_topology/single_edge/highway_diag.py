"""Residual-preconditioned truncated adjoints for arbitrary residual DAGs.
Independent implementation inspired by Highway-BP (Fagnou et al., ICLR 2025).
No third-party code copied. Frozen CPU FP32 neural diagnostics; not training/speed benchmark.
"""
import argparse, itertools, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import pilot

K=(1,2,3,4,8,9)
def flatten(gs):return torch.cat([g.detach().reshape(-1) for g in gs])
def cos(a,b):return float((a.double()@b.double())/(a.double().norm()*b.double().norm()).clamp_min(1e-30))

def inspect(m,b):
    # Reference exact adjoints and parameter gradient.
    ref_logits,ref_g,ref_info=pilot.grad(m,b,'native'); ref_h0=m.input_state.grad.detach(); m.zero_grad(set_to_none=True)
    src,dst,start,bits,target=b
    embed=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1)
    hs=[embed.detach()]; inputs=[]; outputs=[]
    for i,op in enumerate(m.ops,1):
        x=hs[-1].detach().requires_grad_(True); z=op(x,m.mask);inputs.append(x);outputs.append(z)
        with torch.no_grad():
            h=z.detach()
            if m.resid:h=h+hs[-1]
            for s,t in m.edges:
                if t==i:h=h+pilot.ALPHA*hs[s]
            hs.append(h)
    last=hs[-1].detach().requires_grad_(True); logits=m.head(m.norm(last[:,-1])); assert torch.equal(logits.detach(),ref_logits)
    embed_params=list(m.src.parameters())+list(m.dst.parameters())+list(m.role.parameters())+list(m.hop.parameters())
    op_params=list(m.ops.parameters()); end_params=list(m.norm.parameters())+list(m.head.parameters())
    assert [id(p) for p in m.parameters()]==[id(p) for p in embed_params+op_params+end_params]
    loss=F.cross_entropy(logits,target); b8,*eg=torch.autograd.grad(loss,[last]+end_params)
    direct=[torch.zeros_like(b8) for _ in range(8)]+[b8]
    def residual_solve(a):
        v=[x.clone() for x in a]
        for j in range(8,0,-1):
            if m.resid:v[j-1]=v[j-1]+v[j]
            for s,t in m.edges:
                if t==j:v[s]=v[s]+pilot.ALPHA*v[j]
        return v
    def param_direction(v):
        e=torch.autograd.grad(embed,embed_params,grad_outputs=v[0],retain_graph=True)
        o=torch.autograd.grad(outputs,op_params,grad_outputs=v[1:],retain_graph=True)
        return flatten(list(e)+list(o)+eg)
    v=[torch.zeros_like(b8) for _ in range(9)];rows=[]
    for k in range(1,10):
        # First iteration is cheap residual closure; remaining iterations add one nonlinear path factor.
        a=[x.clone() for x in direct]
        if k>1:
            u=torch.autograd.grad(outputs,inputs,grad_outputs=v[1:],retain_graph=True)
            for i in range(8):a[i]=a[i]+u[i]
        v=residual_solve(a)
        if k in K:
            g=param_direction(v); rel=float((g-ref_g).double().norm()/ref_g.double().norm().clamp_min(1e-30)); hrel=float((v[0]-ref_h0).double().norm()/ref_h0.double().norm().clamp_min(1e-30))
            rows.append(dict(k=k,param_rel=rel,param_cos=cos(g,ref_g),query_norm=float(v[0][:,-1].norm()),h0_relative_error=hrel,vjp_iterations=k-1,param_vjp_passes=1))
            if k==9:assert rel<2e-5,rel
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--out',default='highway_diag.json');a=p.parse_args();out=Path(a.out);assert not out.exists();pilot.worker(); prior=Path(a.prior)
    paths=list((prior/'baseline1500').glob('*.pt'))+list((prior/'topology1500').glob('*.pt'));assert len(paths)==48
    result=[];start=time.perf_counter()
    for w in sorted(paths):
        r=json.loads(w.with_suffix('.json').read_text());task,seed,top,local=(r[x] for x in ('task','seed','top','resid'));b=pilot.sample(np.random.default_rng(2026120713),4,task)
        torch.manual_seed(seed);m=pilot.Model(top,local,'native');assert pilot.digest(m.parameters())==r['initial']
        initial=inspect(m,b);assert hashlib.sha256(w.read_bytes()).hexdigest()==r['weights_sha256'];m.load_state_dict(torch.load(w,weights_only=True));final=inspect(m,b)
        result.append(dict(task=task,seed=seed,top=top,local=local,initial=initial,final=final,weight_sha256=r['weights_sha256']))
    out.write_text(json.dumps(dict(records=result,seconds=time.perf_counter()-start,probe_seed=2026120713,batch=4,precision='FP32',reference='native autograd',test='not generated',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2,allow_nan=False)+'\n')
    print('models',len(result),'cases',len(result)*2*len(K),'max_param_error_k9',max(x[k][-1]['param_rel'] for x in result for k in ('initial','final')),'seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
