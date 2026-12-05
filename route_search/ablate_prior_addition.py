#!/usr/bin/env python3
"""Post-training branch ablation of all archived A|BAB addition models.
Does not establish training-time causality; uses a fresh common evaluation set.
"""
import argparse, io, json, zipfile, hashlib
from pathlib import Path
import torch
import numpy as np
from gaf_pilot import config, init_worker
from route_model import RouteModel
from train_routes import evaluate, make_eval

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);init_worker()
    results=[]
    with zipfile.ZipFile(a.archive) as z:
        names=sorted(n for n in z.namelist() if n.startswith(('new_runs/confirm/','new_runs/followup/')) and n.endswith('.pt') and 'addition' in n and 'M2-b52f03374e1dae52df92' in n)
        assert len(names)==12
        for n in names:
            raw=z.read(n);r=json.loads(z.read(n[:-3]+'.json'));j=r['job'];c=config(j);sd=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
            cases={}
            for label,shape in [('both',[['A','BAB']]),('short_only',[['A']]),('long_only',[['BAB']])]:
                model=RouteModel(c,shape);model.load_state_dict(sd)
                cases[label]={}
                for split,n_eval,counts in [('id',2048,[1,2,3,4]),('ood',1536,[5,6,7])]:
                    b=make_eval(c,2026120712,n_eval,counts=counts);m,arr=evaluate(model,b,save_arrays=True);cases[label][split]=m
                    name=Path(n).stem+'_'+label+'_'+split+'.npz';np.savez_compressed(a.output/name,**arr)
            results.append(dict(source=n,weights_sha256=hashlib.sha256(raw).hexdigest(),job=j,cases=cases))
    (a.output/'ablation.json').write_text(json.dumps({'test_seed':2026120712,'interpretation':'Frozen-weight branch removal, not retraining. Test intervention is exploratory.','results':results},indent=2));print('Completed',len(results), 'models x3 modes x2 sets')
if __name__=='__main__':main()
