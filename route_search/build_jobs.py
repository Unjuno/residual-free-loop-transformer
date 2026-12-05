#!/usr/bin/env python3
"""Build, count and freeze the complete agreed discovery manifest."""
import hashlib,json
from collections import Counter
from pathlib import Path
from train_routes import ROOT,PROTOCOL,json_save,source_hashes

def main():
    routes=[json.loads(s) for s in (ROOT/'residual_free_routes_19714.jsonl').read_text().splitlines()]
    assert Counter(r['physical_blocks'] for r in routes)=={2:28,3:617,4:19069}
    jobs=[]
    for r in routes:
        for task in PROTOCOL['tasks']:
            jobs.append({**r,'task':task,'seed':PROTOCOL['discovery_seed'],'scope':'discovery',
                         'job_id':f"{r['id']}_{task}_s{PROTOCOL['discovery_seed']}", 'residual_control':False})
    assert len(jobs)==39428
    for n in [2,3,4]:
        word=''.join(chr(65+i) for i in range(n))*2
        for task in PROTOCOL['tasks']:
            ident=f'CTRL-residual-M{n}'
            jobs.append({'id':ident,'physical_blocks':n,'block_calls':2*n,'stages':[[word]],
                         'stage_count':1,'max_serial_depth':2*n,'min_serial_depth':2*n,
                         'max_parallel_branches':1,'parallel_stages':0,'has_path_revisit':True,
                         'duplicate_branch':False,'fusion':'mean','task':task,'seed':PROTOCOL['discovery_seed'],
                         'scope':'control','job_id':f"{ident}_{task}_s{PROTOCOL['discovery_seed']}",'residual_control':True})
    target=ROOT/'jobs.jsonl'
    data=''.join(json.dumps(j,separators=(',',':'))+'\n' for j in jobs)
    if target.exists() and target.read_text()!=data: raise RuntimeError('Refuse to overwrite a different frozen manifest')
    target.write_text(data)
    freeze={'protocol':PROTOCOL,'job_count':len(jobs),'discovery_job_count':39428,'control_job_count':6,
            'discovery_updates':39428*3000,'source_sha256':source_hashes(),
            'manifest_sha256':hashlib.sha256((ROOT/'residual_free_routes_19714.jsonl').read_bytes()).hexdigest(),
            'jobs_sha256':hashlib.sha256(data.encode()).hexdigest()}
    lock=ROOT/'protocol_lock.json'
    if lock.exists() and json.loads(lock.read_text()) != freeze:
        raise RuntimeError('Existing protocol lock differs; create a new versioned study instead of overwriting')
    json_save(lock,freeze)
    print(json.dumps(freeze,indent=2))
if __name__=='__main__': main()
