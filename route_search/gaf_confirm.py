#!/usr/bin/env python3
"""Independent paired check of the exploratory addition OOD effect.
Frozen seeds 6103,6104,6105; ABAB? no: only A | BAB, identity vs gain2.
No adaptation to evaluation results; test set regenerated with a new seed.
"""
import argparse,json,itertools,hashlib
from pathlib import Path
import numpy as np
import torch
from gaf_pilot import run,init_worker,GAFModel,config,make_eval,evaluate,hardware

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='gaf/confirm');p.add_argument('--workers',type=int,default=4);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    seeds=[6103,6104,6105];r=next(r for r in map(json.loads,Path('residual_free_routes_19714.jsonl').open()) if r['stages']==[['A','BAB']] and r['physical_blocks']==2)
    jobs=[dict(id=f"{r['id']}_{m}_addition_s{s}",route_id=r['id'],stages=r['stages'],physical_blocks=2,mode=m,task='addition',seed=s,dim=64,batch=32,steps=1500,warmup=100,residual=False,output=str(out),min_depth=1,max_depth=3,revisit=True) for s,m in itertools.product(seeds,['identity','gain2'])]
    lock={'jobs':jobs,'test_seed':2026120607,'test_id_n':2048,'test_ood_n':1536,'analysis':'All 3 paired seeds, no exclusions. Descriptive support threshold: gain2 OOD improvement >5 percentage points in all 3 pairs, both variants ID accuracy >=95% in all pairs. This is not a powered confirmatory significance test.'}
    text=json.dumps(lock,indent=2)+'\n';lp=out/'protocol.json';
    if lp.exists() and lp.read_text()!=text:raise RuntimeError('protocol differs')
    lp.write_text(text);(out/'jobs.json').write_text(json.dumps(jobs,indent=2));init_worker();(out/'hardware.json').write_text(json.dumps(hardware(),indent=2));run(jobs,a.workers)
    # All jobs must complete before test generation.
    records={j['id']:json.loads((out/(j['id']+'.json')).read_text()) for j in jobs};assert all(r['updates']==1500 and r['failure'] is None for r in records.values())
    pp=out/'test_predictions';pp.mkdir(exist_ok=True);rows=[]
    for j in jobs:
        c=config(j);m=GAFModel(c,j['stages'],j['mode'],False);m.load_state_dict(torch.load(out/(j['id']+'.pt'),weights_only=True));idb=make_eval(c,lock['test_seed'],lock['test_id_n']);oodb=make_eval(c,lock['test_seed'],lock['test_ood_n'],[5,6,7]);idme,ida=evaluate(m,idb,save_arrays=True);oodme,ooda=evaluate(m,oodb,save_arrays=True);np.savez_compressed(pp/(j['id']+'.npz'),**ida,**{'ood_'+k:v for k,v in ooda.items()});rows.append({'job':j,'train':records[j['id']]['train'],'validation':records[j['id']]['validation'],'test':idme,'ood':oodme,'weights_sha256':hashlib.sha256((out/(j['id']+'.pt')).read_bytes()).hexdigest()})
    (out/'test_results.json').write_text(json.dumps(rows,indent=2));print('CONFIRM complete',len(rows),flush=True)
if __name__=='__main__':main()
