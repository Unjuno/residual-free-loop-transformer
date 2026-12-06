"""Matched residual x route x backward gain factorial; new seeds.
Uses exact previous RouteModel/GAF implementation, with no forward input reinjection.
All cells paired on seed, task, initial parameter arrays, training stream.
"""
import itertools, json, hashlib, sys, time, os
from pathlib import Path
import numpy as np
import torch
from gaf_pilot import train, run, init_worker, GAFModel, config, diagnostic, hardware, make_eval, evaluate
from route_model import RouteModel
from train_routes import sampler, params_hash, batch_digest
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'
SEEDS=[6120,6121,6122]
STEPS=1500
TASKS=['memory','addition']
PARALLEL={'memory':[['A','BCABC']], 'addition':[['AB','BC','CA']]}
TEST_SEED=2026120617
def jobs():
    for s,t,route,resid,mode in itertools.product(SEEDS,TASKS,['serial','parallel'],[False,True],['identity','gain2']):
        stages=[['ABCABC']] if route=='serial' else PARALLEL[t]
        yield dict(id=f'{t}_{route}_r{int(resid)}_{mode}_s{s}',route_id=route,stages=stages,physical_blocks=3,mode=mode,task=t,seed=s,dim=64,batch=32,steps=STEPS,warmup=100,residual=resid,output=str(OUT),min_depth=min(map(len,stages[0])),max_depth=max(map(len,stages[0])),revisit=any(len(set(b))<len(b) for b in stages[0]))
def preflight():
    init_worker()
    checks=[]
    for t,route,r in itertools.product(TASKS,['serial','parallel'],[False,True]):
        j=next(x for x in jobs() if x['task']==t and x['route_id']==route and x['residual']==r)
        c=config(j); torch.manual_seed(c.seed)
        ref=RouteModel(c,j['stages'],r)
        a=GAFModel(c,j['stages'],'identity',r); a.load_state_dict(ref.state_dict())
        b=GAFModel(c,j['stages'],'gain2',r); b.load_state_dict(ref.state_dict())
        batch=sampler(t)(np.random.default_rng(100),8,c)
        x=ref(batch); y=a(batch); zz=b(batch)
        assert torch.equal(x,y) and torch.equal(y,zz)
        F.cross_entropy(x,batch['target']).backward()
        F.cross_entropy(y,batch['target']).backward()
        rg=torch.cat([p.grad.flatten() for p in ref.parameters()]); ag=torch.cat([p.grad.flatten() for p in a.parameters()]); rel=float((rg-ag).norm()/rg.norm().clamp_min(1e-30)); assert rel<1e-6
        di,g=diagnostic(b,batch); d0,g0=diagnostic(a,batch)
        assert torch.isfinite(g).all()
        checks.append(dict(task=t,route=route,residual=r,forward_equal=True,identity_grad_bitwise_equal=bool(torch.equal(rg,ag)),identity_grad_relative_error=rel,params=params_hash(ref),query_gain=di['query_grad_norm']/max(d0['query_grad_norm'],1e-30)))
    return checks
def main():
    OUT.mkdir(exist_ok=True)
    j=list(jobs())
    lock=dict(jobs=j, test_seed=TEST_SEED, test_n=2048, ood_n=1536,
        analysis="All completed full paired seed panels reported; no exclusion by performance. Primary matched residual/no-residual delta for each route/gain, and parallel and gain effects within each residual state. OOD is primary for addition; ID is primary for memory. Practical superiority: >2pp mean paired advantage and all 3 paired differences positive; noninferiority descriptive: >=-2pp for all 3. With n=3 descriptive, not powered. No selection on Test. Seed 6120,6121,6122 all new. If runtime constrained stop only at complete groups or explicitly disclose incomplete groups.")
    p=ROOT/'protocol.json'; s=json.dumps(lock,indent=2)
    if p.exists(): assert p.read_text()==s
    else:p.write_text(s)
    if not (ROOT/'preflight.json').exists():
        (ROOT/'preflight.json').write_text(json.dumps(preflight(),indent=2))
    (ROOT/'hardware.json').write_text(json.dumps({**hardware(),'workers':4,'steps':STEPS},indent=2))
    run(j,4)
    # Generate test only after all planned training has completed.
    do_eval(j)
def do_eval(j=None):
    if j is None:j=list(jobs())
    init_worker()
    rows=[]; pp=ROOT/'predictions';pp.mkdir(exist_ok=True)
    for job in j:
        p=OUT/(job['id']+'.json')
        if not p.exists(): continue
        rec=json.loads(p.read_text())
        if rec['updates']!=STEPS or rec['failure'] is not None: continue
        assert rec['job']==job
        m=GAFModel(config(job),job['stages'],job['mode'],job['residual'])
        w=p.with_suffix('.pt');m.load_state_dict(torch.load(w,weights_only=True))
        c=config(job); mb=make_eval(c,TEST_SEED,2048)
        metrics,arr=evaluate(m,mb,save_arrays=True)
        assert metrics['correct']==int((arr['prediction']==arr['target']).sum())
        ood=None
        if job['task']=='addition':
            ood,oa=evaluate(m,make_eval(c,TEST_SEED,1536,[5,6,7]),save_arrays=True)
            assert ood['correct']==int((oa['prediction']==oa['target']).sum())
            arr.update({'ood_'+k:v for k,v in oa.items()})
        np.savez_compressed(pp/(job['id']+'.npz'),**arr)
        rows.append({**rec,'test':metrics,'ood':ood,'weight_sha256':hashlib.sha256(w.read_bytes()).hexdigest()})
    (ROOT/'test_results.json').write_text(json.dumps(rows,indent=2))
    print('EVALUATED',len(rows),flush=True)
if __name__=='__main__':
    if '--eval-only' in sys.argv: do_eval()
    else: main()
