#!/usr/bin/env python3
"""Train one branch from scratch, retaining the two physical block parameter slots.
Compare with archived A|BAB runs at same seed. No claim of matched FLOPs.
"""
import argparse,itertools,json,hashlib
from pathlib import Path
import torch,numpy as np
from gaf_pilot import GAFModel,config,run,init_worker,make_eval,evaluate,hardware

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--eval',action='store_true');a=p.parse_args();o=a.output;o.mkdir(parents=True,exist_ok=True)
    if not a.eval:
        init_worker();jobs=[]
        for seed,(label,shape,depth),mode in itertools.product((6102,6103),(('short',[['A']],1),('long',[['BAB']],3)),('identity','gain2')):
            jobs.append(dict(id=f'{label}_{mode}_addition_s{seed}',route_id=label,stages=shape,physical_blocks=2,mode=mode,task='addition',seed=seed,dim=64,batch=32,steps=1500,warmup=100,residual=False,output=str(o),min_depth=depth,max_depth=depth,revisit=depth==3))
        (o/'jobs.json').write_text(json.dumps(jobs,indent=2));(o/'hardware.json').write_text(json.dumps(hardware(),indent=2));run(jobs,a.workers);return
    init_worker();jobs=json.loads((o/'jobs.json').read_text());rows=[]
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    lock={'test_seed':2026120712,'id_n':2048,'ood_n':1536,'policy':'All fixed retraining conditions; same fresh sets as old frozen branch ablations','jobs_sha256':sha(o/'jobs.json'),'result_sha256':{},'weights_sha256':{}}
    for j in jobs:
        k=j['id'];r=json.loads((o/(k+'.json')).read_text());assert r['job']==j and r['updates']==1500 and r['failure'] is None
        lock['result_sha256'][k]=sha(o/(k+'.json'));lock['weights_sha256'][k]=sha(o/(k+'.pt'))
    lp=o/'test_lock.json';lt=json.dumps(lock,indent=2,sort_keys=True)+'\n'
    if lp.exists():assert lp.read_text()==lt
    else:lp.write_text(lt)
    pred=o/'test_predictions';pred.mkdir(exist_ok=True)
    for j in jobs:
        k=j['id'];r=json.loads((o/(k+'.json')).read_text());c=config(j);m=GAFModel(c,j['stages'],j['mode'],False);m.load_state_dict(torch.load(o/(k+'.pt'),weights_only=True));idmet,ia=evaluate(m,make_eval(c,lock['test_seed'],2048),save_arrays=True);oom,oa=evaluate(m,make_eval(c,lock['test_seed'],1536,counts=[5,6,7]),save_arrays=True);np.savez_compressed(pred/(k+'.npz'),**ia,**{'ood_'+x:y for x,y in oa.items()});rows.append(dict(job=j,train=r['train'],validation=r['validation'],test=idmet,ood=oom,initial_hash=r['initial_hash'],train_stream_sha256=r['train_stream_sha256']))
    (o/'test_results.json').write_text(json.dumps(rows,indent=2));print('Retrain test complete',len(rows))
if __name__=='__main__':main()
