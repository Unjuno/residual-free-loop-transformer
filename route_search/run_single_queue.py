#!/usr/bin/env python3
"""Low-memory sequential fallback; invokes the unchanged frozen trainer."""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,resource,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--blocks',type=int,nargs='+',default=[2])
    p.add_argument('--limit',type=int)
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    args=p.parse_args()
    if args.limit is not None and args.limit<0: p.error('limit must be nonnegative')
    lock=json.loads((ROOT/'protocol_lock.json').read_text())
    assert digest(ROOT/'jobs.jsonl')==lock['jobs_sha256']
    assert digest(ROOT/'residual_free_routes_19714.jsonl')==lock['manifest_sha256']
    jobs=[];scope_count=0;finished=0
    with (ROOT/'jobs.jsonl').open() as f:
        for line in f:
            job=json.loads(line)
            if job['physical_blocks'] not in args.blocks:continue
            scope_count+=1
            rp=args.output/job['job_id']/'result.json'
            if rp.exists():
                r=json.loads(rp.read_text())
                if r['job']!=job or r['source_sha256']!=lock['source_sha256']:
                    raise RuntimeError('Existing result differs from frozen job/source')
                if r['status'] not in ['completed','numerical_failure']:
                    raise RuntimeError('Unexpected terminal status')
                if r['status']=='completed' and r['completed_updates']!=3000:
                    raise RuntimeError('Incomplete update count in a completed result')
                finished+=1
            else:jobs.append(job)
    jobs.sort(key=lambda j:(j['physical_blocks'],j['scope']!='control',j['max_serial_depth'],j['id'],j['task']))
    unfinished=len(jobs)
    if args.limit is not None:jobs=jobs[:args.limit]
    print(json.dumps({'mode':'single_process','workers':1,'queued':len(jobs),'scope_count':scope_count,
                      'already_terminal':finished,'deferred_by_limit':unfinished-len(jobs)}),flush=True)
    from train_routes import train,source_hashes
    if source_hashes()!=lock['source_sha256']:raise RuntimeError('Training source changed')
    start=time.perf_counter()
    for job in jobs:
        print(json.dumps({'job_started':job['job_id']}),flush=True)
        result=train(job,args.output)
        record={'runner':'single_process','workers_per_queue':1,'training_source_unchanged':True,
                'runner_sha256':digest(__file__),'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        (args.output/job['job_id']/'execution_mode.json').write_text(json.dumps(record,indent=2)+'\n')
        event={'job_id':job['job_id'],'status':result['status'],'updates':result.get('completed_updates',result.get('step')),
               'validation_accuracy':result.get('validation',{}).get('accuracy'),'seconds':result.get('training_seconds'),
               'queue_seconds':time.perf_counter()-start,**record}
        with (args.output/'single_queue_history.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
        if result['status']!='completed':return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
