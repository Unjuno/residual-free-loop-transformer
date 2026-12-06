"""Controlled single-thread CPU forward latency; equal shapes and weights."""
import json,time,itertools
from pathlib import Path
import numpy as np
import torch
from gaf_pilot import init_worker, config, GAFModel
from train_routes import sampler
from matched_factorial import jobs
ROOT=Path(__file__).resolve().parent
def main():
    init_worker()
    rows=[]
    for task,route in itertools.product(['memory','addition'],['serial','parallel']):
        j=next(j for j in jobs() if j['task']==task and j['route_id']==route and j['seed']==6120 and not j['residual'] and j['mode']=='identity')
        path=ROOT/'runs'/(j['id']+'.pt')
        if not path.exists():continue
        c=config(j);w=torch.load(path,weights_only=True); models=[]
        for residual in [False,True]:
            m=GAFModel(c,j['stages'],'identity',residual);m.load_state_dict(w);m.eval();models.append(m)
        for b in [1,32]:
            x=sampler(task)(np.random.default_rng(720000),b,c)
            times=[[],[]]
            with torch.inference_mode():
                for m in models:
                    for _ in range(20):m(x)
                for rep in range(5):
                    for k in ([0,1] if rep%2==0 else [1,0]):
                        start=time.perf_counter()
                        for _ in range(30):models[k](x)
                        times[k].append(1000*(time.perf_counter()-start)/30)
            for k in [0,1]:
                rows.append(dict(task=task,route=route,batch=b,residual=bool(k),median_ms=float(np.median(times[k])),range_ms=[min(times[k]),max(times[k])],repeats_ms=times[k]))
    (ROOT/'timing.json').write_text(json.dumps(rows,indent=2))
    print('latency cells',len(rows),flush=True)
if __name__=='__main__':main()
