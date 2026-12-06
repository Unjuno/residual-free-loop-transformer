"""Matched direct replication of prior A/BAB and BAB addition results.
Fixed new seeds, no selection; same 1500-update protocol and test seed as primary.
"""
import itertools,json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
from gaf_pilot import run, init_worker, GAFModel, config, hardware, make_eval, evaluate
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'secondary_runs'
SEEDS=[6120,6121,6122]
STEPS=1500
def jobs():
    for s,route,r,m in itertools.product(SEEDS,['parallel_abab','long_bab'],[False,True],['identity','gain2']):
        stages=[['A','BAB']] if route=='parallel_abab' else [['BAB']]
        yield dict(id=f'addition_{route}_r{int(r)}_{m}_s{s}',route_id=route,stages=stages,physical_blocks=2,mode=m,task='addition',seed=s,dim=64,batch=32,steps=STEPS,warmup=100,residual=r,output=str(OUT),min_depth=min(map(len,stages[0])),max_depth=max(map(len,stages[0])),revisit=True)
def evaluate_all(j):
    init_worker(); rows=[]; pp=ROOT/'secondary_predictions';pp.mkdir(exist_ok=True)
    for job in j:
        p=OUT/(job['id']+'.json')
        if not p.exists():continue
        rec=json.loads(p.read_text())
        if rec['updates']!=STEPS or rec['failure'] is not None:continue
        assert rec['job']==job
        c=config(job); model=GAFModel(c,job['stages'],job['mode'],job['residual'])
        w=p.with_suffix('.pt');model.load_state_dict(torch.load(w,weights_only=True))
        m,arr=evaluate(model,make_eval(c,2026120617,2048),save_arrays=True)
        o,oa=evaluate(model,make_eval(c,2026120617,1536,[5,6,7]),save_arrays=True)
        arr.update({'ood_'+k:v for k,v in oa.items()})
        np.savez_compressed(pp/(job['id']+'.npz'),**arr)
        assert m['correct']==int((arr['prediction']==arr['target']).sum())
        assert o['correct']==int((oa['prediction']==oa['target']).sum())
        rows.append({**rec,'test':m,'ood':o,'weight_sha256':hashlib.sha256(w.read_bytes()).hexdigest()})
    (ROOT/'secondary_test_results.json').write_text(json.dumps(rows,indent=2))
    print('SECONDARY EVALUATED',len(rows),flush=True)
if __name__=='__main__':
    j=list(jobs());OUT.mkdir(exist_ok=True)
    lock={'jobs':j,'test_seed':2026120617,'test_n':2048,'ood_n':1536,'analysis':'Secondary direct check of prior two-block A/BAB and BAB findings. All paired differences; three new seeds. Compare residual removal and gain within each route, not different total calls. No test selection.'}
    p=ROOT/'secondary_protocol.json'
    if p.exists():assert p.read_text()==json.dumps(lock,indent=2)
    else:p.write_text(json.dumps(lock,indent=2))
    if '--eval-only' not in sys.argv:run(j,4)
    evaluate_all(j)
