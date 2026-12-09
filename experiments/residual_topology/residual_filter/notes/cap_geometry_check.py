"""Four frozen autograd calls; no optimizer, model training or selection."""
import hashlib,json,math,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import engine as e
import torch

e.pilot.worker();e.locked()
assert not (R/'notes/cap_geometry_checks.json').exists()
rows=[]
for dtype in (torch.float64,torch.float32):
    theta=torch.tensor(1.,dtype=dtype,requires_grad=True)
    x=torch.stack((theta,theta*0)).reshape(1,2)
    J=torch.tensor([[-2.,-3.],[0.,0.]],dtype=dtype)
    y=x+x@J.T
    true=torch.autograd.grad(y[:,0].square().sum()/2,theta)[0]
    theta=torch.tensor(1.,dtype=dtype,requires_grad=True)
    x=torch.stack((theta,theta*0)).reshape(1,2)
    skip,branch=e.FilterFork.apply(x,'cap',None,0)
    y=skip+branch@J.T
    modified=torch.autograd.grad(y[:,0].square().sum()/2,theta)[0]
    expected=-1+2/math.sqrt(13)
    assert abs(float(true)-1.)<1e-6 and abs(float(modified)-expected)<1e-6
    updated=1.-.1*float(modified)
    assert updated**2/2>.5
    s=torch.tensor([[2e-13]],dtype=dtype);b=torch.tensor([[-4e-13]],dtype=dtype)
    g=s+b;gc=s+e.filtered_branch(s,b,'cap');dot=float((g*gc).sum())
    assert dot<0
    rows.append(dict(dtype=str(dtype),true_parameter_gradient=float(true),cap_parameter_gradient=float(modified),
        local_input_dot=-1+11/math.sqrt(13),eta=.1,next_parameter=updated,next_loss=updated**2/2,
        epsilon_true_gradient=float(g.item()),epsilon_cap_gradient=float(gc.item()),epsilon_dot=dot))
algebra=[]
for u,v in [(1.,.5),(1.,1.),(1.,2.),(2.,5.)]:
    for cosine in (-1.,-.5,0.,.5,1.):
        s=torch.tensor([u,0.],dtype=torch.float64)
        b=torch.tensor([v*cosine,v*math.sqrt(max(0.,1-cosine*cosine))],dtype=torch.float64)
        capped=s+min(1.,u/v)*b;g=s+b;dot=float(g@capped)
        expected=float(g@g) if v<=u else u*(u+v)*(1+cosine)
        assert abs(dot-expected)<1e-12 and dot>=-1e-12
        algebra.append(dict(u=u,v=v,cosine=cosine,dot=dot,expected=expected))
for s,b in [(torch.zeros(2),torch.tensor([1.,2.])),(torch.tensor([1.,2.]),torch.zeros(2))]:
    dot=float((s+b)@(s+e.filtered_branch(s,b,'cap')));assert dot>=0
    algebra.append(dict(zero_case=True,dot=dot))
e.dump(R/'notes/cap_geometry_checks.json',dict(post_screen_theory=True,source_sha256=e.sha(__file__),
    engine_sha256=e.sha(R/'engine.py'),torch=torch.__version__,backend='CPU math only; no attention',
    optimizer_updates=0,autograd_calls=4,parameter_cases=2,epsilon_cases=2,algebra_cases=22,
    rows=rows,algebra=algebra,passed=True,
    scope='Exact mathematical counterexamples with floating-point spot checks, not empirical explanation of observed training failures.'))
print(json.dumps(rows,indent=2))
