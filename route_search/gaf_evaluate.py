#!/usr/bin/env python3
"""Evaluate only after all frozen jobs have finished; save full metrics and predictions."""
import argparse,json,hashlib,sys,itertools,csv,time
from pathlib import Path
import numpy as np
import torch
from gaf_pilot import GAFModel,config,diagnostic,init_worker,make_eval,evaluate,params_hash,sampler
import torch.nn.functional as F

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--all',action='store_true',help='evaluate every fixed comparison instead of validation-selected modes');a=p.parse_args();out=a.directory;init_worker();jobs=json.loads((out/'jobs.json').read_text())
    results={j['id']:json.loads((out/(j['id']+'.json')).read_text()) for j in jobs}
    assert all(r['job']==j and r['failure'] is None and r['updates']==j['steps'] for j in jobs for r in [results[j['id']]])
    selected={}
    for task in sorted(set(j['task'] for j in jobs)):
        for mode in sorted(set(j['mode'] for j in jobs)):
            pool=[r for r in results.values() if r['job']['task']==task and r['job']['mode']==mode and not r['job']['route_id'].startswith('CTRL')]
            if pool:
                best=min(pool,key=lambda r:(-r['validation']['accuracy'],r['validation']['loss'],r['job']['max_depth'],r['job']['route_id']))
                selected[task+'/'+mode]=best['job']['id']
    lock={'jobs_sha256':sha(out/'jobs.json'),'selection':'validation accuracy desc, loss asc, max depth asc, route id asc; selection fixed before independent test','selected_by_task_mode':selected,'test_ids':sorted(results) if a.all else sorted(set(selected.values())),'test_seed':2026120599,'id_n':2048,'ood_n':1536,'weights_sha256':{k:sha(out/(k+'.pt')) for k in results},'result_sha256':{k:sha(out/(k+'.json')) for k in results}}
    lockpath=out/'test_lock.json'; locktext=json.dumps(lock,indent=2,sort_keys=True)+'\n'
    if lockpath.exists() and lockpath.read_text()!=locktext:raise RuntimeError('test lock already exists and differs')
    lockpath.write_text(locktext); report=[]; pred_dir=out/'test_predictions';pred_dir.mkdir(exist_ok=True)
    for k in lock['test_ids']:
        r=results[k];j=r['job'];c=config(j);m=GAFModel(c,j['stages'],j['mode'],j['residual']);m.load_state_dict(torch.load(out/(k+'.pt'),weights_only=True))
        test=make_eval(c,lock['test_seed'],lock['id_n']);me,arrays=evaluate(m,test,save_arrays=True);extras={};ood=None
        if j['task']=='addition':ood,aa=evaluate(m,make_eval(c,lock['test_seed'],lock['ood_n'],counts=[5,6,7]),save_arrays=True);extras={'ood_'+n:v for n,v in aa.items()}
        np.savez_compressed(pred_dir/(k+'.npz'),**arrays,**extras)
        b=sampler(c.task)(np.random.default_rng(700000+c.seed),c.batch,c);d,g=diagnostic(m,b);m.mode='identity';true,g0=diagnostic(m,b);m.mode=j['mode'];d['param_grad_cos_to_exact']=float(F.cosine_similarity(g,g0,dim=0));d['true_query_grad_norm']=true['query_grad_norm'];d['true_input_grad_norm']=true['input_grad_norm']
        report.append({'job':j,'train':r['train'],'validation':r['validation'],'test':me,'ood':ood,'final_diagnostic':d,'initial_diagnostic':r['initial_diagnostic'],'weights_sha256':lock['weights_sha256'][k]})
    (out/'test_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print('Test complete',len(report),flush=True)
if __name__=='__main__':main()
