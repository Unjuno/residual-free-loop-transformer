"""Exploratory fixed 750-step long-edge switching; both adjoints exact.
Local residual off only. A and B constant controls from prior study. Test untouched.
"""
import argparse,itertools,hashlib,json,multiprocessing as mp,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import pilot
STEPS=1500; SWITCH=750

def run(j):
    task,seed,schedule,out=j; p=Path(out)/f'{task}_{seed}_{schedule}.json';assert not p.exists()
    torch.manual_seed(seed);m=pilot.Model('B',False,'exact');ih=pilot.digest(m.parameters());params=sum(x.numel() for x in m.parameters())
    def set_edge(active):m.edges=pilot.EDGES['B'] if active else ()
    first=schedule=='early';set_edge(first)
    rng=np.random.default_rng(700000+seed); val=pilot.sample(np.random.default_rng(2026120701),512,task);ood=pilot.sample(np.random.default_rng(2026120702),512,task,True) if task=='addition' else None
    def evaluation():return dict(val=pilot.evaluate(m,val),ood_val=pilot.evaluate(m,ood) if ood is not None else None)
    b0=pilot.sample(np.random.default_rng(700000+seed),pilot.BATCH,task); diag=pilot.diagnostic(m,b0,'exact')
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False);chain=hashlib.sha256();curve=[];clips=0;start=time.perf_counter();failure=None;done=0;switch=None
    for step in range(1,STEPS+1):
        if step==SWITCH+1:
            pre=evaluation();set_edge(not first);post=evaluation();switch={'pre':pre,'post':post,'after_updates':SWITCH}
        b=pilot.sample(rng,pilot.BATCH,task);chain.update(bytes.fromhex(pilot.digest(b)));opt.param_groups[0]['lr']=.001*min(1,step/30)
        opt.zero_grad(set_to_none=True);z=m(b);loss=F.cross_entropy(z,b[-1]);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(gn):failure='nonfinite';break
        opt.step();done=step;clips+=int(gn>1)
        if step in (1,50,100,150,300,600,750,751,1000,1500):curve.append([step,float(loss.detach()),int((z.argmax(-1)==b[-1]).sum()),float(gn)])
    seconds=time.perf_counter()-start
    row=dict(task=task,seed=seed,schedule=schedule,local=0,steps=done,failure=failure,params=params,initial=ih,stream=chain.hexdigest(),seconds=seconds,clips=clips,curve=curve,initial_diagnostic=diag,switch=switch,final_edge_on=not first)
    if not failure:
        row.update(evaluation());row['final_diagnostic']=pilot.diagnostic(m,b0,'exact');torch.save(m.state_dict(),p.with_suffix('.pt'));row['weights_sha256']=hashlib.sha256(p.with_suffix('.pt').read_bytes()).hexdigest()
    p.write_text(json.dumps(row,allow_nan=False)+'\n');return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='schedule1500');p.add_argument('--workers',type=int,default=1);p.add_argument('--prior',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=False);prior=Path(a.prior)
    jobs=[(t,s,k,str(out)) for t,s,k in itertools.product(pilot.TASKS,pilot.SEEDS,('early','late'))]
    lock=dict(jobs=jobs,switch=SWITCH,steps=STEPS,workers=a.workers,source_sha256=hashlib.sha256(Path(pilot.__file__).read_bytes()).hexdigest(),runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selection='all 12 local-off cases; fixed before training; same previous seed/data; exploratory',test='not generated')
    (out/'protocol.json').write_text(json.dumps(lock,indent=2)+'\n');rows=[];start=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):
            rows.append(r);print(i,len(jobs),r['task'],r['seed'],r['schedule'],r.get('val'),r.get('ood_val'),r['switch'],flush=True)
    for r in rows:
        top='B' if r['schedule']=='early' else 'A';d='topology1500' if top=='B' else 'baseline1500'; ref=json.loads((prior/d/f"{r['task']}_{r['seed']}_{top}_0_exact.json").read_text());assert (r['initial'],r['stream'],r['params'])==(ref['initial'],ref['stream'],ref['params']);rc=[x for x in ref['curve'] if x[0]<=600];assert rc==[x for x in r['curve'] if x[0]<=600]
    result=dict(planned=len(jobs),completed=sum(r['steps']==STEPS and not r['failure'] for r in rows),matched_prior_initial_stream_params=True,first_600_step_curve_checkpoints_bitwise=True,wall_seconds=time.perf_counter()-start,test_generated=False)
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':main()
