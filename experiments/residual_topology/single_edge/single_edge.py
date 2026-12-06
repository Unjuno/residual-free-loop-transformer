"""Fixed 21 nonadjacent single edges: original 1500-step CPU protocol.
Reuse A/B previous exact controls; no test generation or outcome-based stopping.
Each new cell is saved separately, so interrupted panels can be resumed.
"""
import argparse, hashlib, itertools, json, multiprocessing as mp, platform, time
from pathlib import Path
import pilot
import torch, numpy as np
EDGES={(s,t):f'e{s}_{t}' for s in range(1,9) for t in range(s+2,9)}
assert len(EDGES)==21
pilot.EDGES.update({name:(edge,) for edge,name in EDGES.items()})
SEEDS=tuple(pilot.SEEDS)
TASKS=tuple(pilot.TASKS)
STEPS=1500

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def name(job):
    task,seed,top,r,mode,steps,out=job
    return Path(out)/f'{task}_{seed}_{top}_{r}_{mode}.json'

def valid(job):
    p=name(job)
    if not p.exists(): return False
    r=json.loads(p.read_text()); task,seed,top,local,mode,steps,out=job
    assert (r['task'],r['seed'],r['top'],r['resid'],r['mode'])==(task,seed,top,local,mode)
    if r['failure'] is None:
        assert r['steps']==steps and r['weights_sha256']==sha(p.with_suffix('.pt'))
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='single1500');p.add_argument('--workers',type=int,default=4);p.add_argument('--seed-count',type=int,default=3,choices=(1,2,3));a=p.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True)
    jobs=[(task,seed,top,r,'exact',STEPS,str(out)) for seed,task,(edge,top),r in itertools.product(SEEDS,TASKS,EDGES.items(),(0,1)) if edge!=(1,8)]
    assert len(jobs)==240
    lock={'jobs':jobs,'edges':{v:list(k) for k,v in EDGES.items()},'reused':['A','B=1->8'],'source_sha256':sha(Path(pilot.__file__)),'runner_sha256':sha(__file__),'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'cpu_model':next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'cpu_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'memory_limit':Path('/sys/fs/cgroup/memory.max').read_text().strip(),'workers':a.workers,'threads':1,'steps':STEPS,'precision':'FP32','width':pilot.WIDTH,'batch':pilot.BATCH,'alpha':pilot.ALPHA,'selection':'validation only; every single-edge cell included; seed-major scheduling; no performance-based pruning','test':'not generated'}
    f=out/'protocol.json'; encoded=json.dumps(lock,indent=2)+'\n'
    if f.exists(): assert f.read_text()==encoded
    else: f.write_text(encoded)
    todo=[j for j in jobs if j[1] in SEEDS[:a.seed_count] and not valid(j)]
    start=time.perf_counter(); print('planned',len(jobs),'dispatch',len(todo),flush=True)
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(pilot.run,todo),1):
            print(i,len(todo),r['task'],r['seed'],r['top'],r['resid'],r.get('val'),r.get('ood_val'),flush=True)
    completed=[j for j in jobs if valid(j)]
    audit={'planned':len(jobs),'recorded':len(completed),'completed':sum(json.loads(name(j).read_text())['failure'] is None for j in completed),'failed':sum(json.loads(name(j).read_text())['failure'] is not None for j in completed),'pending':len(jobs)-len(completed),'wall_seconds_this_invocation':time.perf_counter()-start,'test_generated':False}
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n'); print(audit,flush=True)
if __name__=='__main__': main()
