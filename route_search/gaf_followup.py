#!/usr/bin/env python3
"""Predeclared deeper training comparison. No test data until training completes."""
import argparse,json,itertools
from pathlib import Path
from gaf_pilot import MODES,run,audit,hardware

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='gaf/followup');p.add_argument('--workers',type=int,default=4);p.add_argument('--steps',type=int,default=1500);p.add_argument('--seed',type=int,default=6102);a=p.parse_args(); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    routes=[r for r in map(json.loads,Path('residual_free_routes_19714.jsonl').open()) if r['physical_blocks']==2]
    shapes=[[['ABAB']],[['A','BAB']]]
    jobs=[]
    for shape in shapes:
        r=next(r for r in routes if r['stages']==shape)
        for mode,task in itertools.product(MODES,['memory','addition']):
            jobs.append(dict(id=f"{r['id']}_{mode}_{task}_s{a.seed}",route_id=r['id'],stages=shape,physical_blocks=2,mode=mode,task=task,seed=a.seed,dim=64,batch=32,steps=a.steps,warmup=100,residual=False,output=str(out),min_depth=r['min_serial_depth'],max_depth=r['max_serial_depth'],revisit=True))
    # Positive residual control, shallow single-block negative control on recurrence necessity.
    for name,shape,resid,mind,maxd in [('CTRL-residual',[['ABAB']],True,4,4),('CTRL-shallow',[['A']],False,1,1)]:
        for task in ['memory','addition']:
            jobs.append(dict(id=f'{name}_{task}_s{a.seed}',route_id=name,stages=shape,physical_blocks=2,mode='identity',task=task,seed=a.seed,dim=64,batch=32,steps=a.steps,warmup=100,residual=resid,output=str(out),min_depth=mind,max_depth=maxd,revisit=resid))
    (out/'jobs.json').write_text(json.dumps(jobs,indent=2));(out/'audit.json').write_text(json.dumps(audit(),indent=2));(out/'hardware.json').write_text(json.dumps(hardware(),indent=2));run(jobs,a.workers)
if __name__=='__main__':main()
