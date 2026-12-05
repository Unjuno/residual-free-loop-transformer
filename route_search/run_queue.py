#!/usr/bin/env python3
"""Bounded resumable subprocess queue. No candidate filtering by performance."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--blocks',type=int,nargs='+',default=[2])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int)
    p.add_argument('--jobs',type=Path,default=ROOT/'jobs.jsonl')
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    args=p.parse_args()
    jobs=[json.loads(s) for s in args.jobs.read_text().splitlines()]
    jobs=[j for j in jobs if j['physical_blocks'] in args.blocks]
    jobs.sort(key=lambda j:(j['physical_blocks'],j['scope']!='control',j['max_serial_depth'],j['id'],j['task']))
    hash_names=['train_routes.py','route_model.py','base/experiment.py','base/addition_run.py']
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in hash_names}
    pending=[]
    for j in jobs:
        result_path=args.output/j['job_id']/'result.json'
        if not result_path.exists(): pending.append(j); continue
        result=json.loads(result_path.read_text())
        if result['job'] != j or result['source_sha256'] != source_hashes:
            raise RuntimeError('Existing result has a different job/source: '+j['job_id'])
        if result['status'] not in ['completed','numerical_failure']:
            raise RuntimeError('Unexpected terminal status: '+j['job_id'])
    unfinished_count=len(pending)
    if args.limit is not None: pending=pending[:args.limit]
    args.output.mkdir(parents=True,exist_ok=True)
    print(json.dumps({'queued':len(pending),'total_scope':len(jobs),'already_finished':len(jobs)-unfinished_count,
                      'deferred_by_limit':unfinished_count-len(pending),
                      'workers':args.workers,'block_sizes':args.blocks}),flush=True)
    start=time.perf_counter()
    def run(job):
        run_dir=args.output/job['job_id'];run_dir.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ);env['OMP_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1'
        cmd=[sys.executable,str(ROOT/'train_routes.py'),'--jobs',str(args.jobs),'--job-id',job['job_id'],'--output',str(args.output)]
        with (run_dir/'process.log').open('a') as log:
            proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        result_path=run_dir/'result.json'
        if result_path.exists():
            result=json.loads(result_path.read_text())
            return {'job_id':job['job_id'],'status':result['status'],'seconds':result.get('training_seconds'),
                    'validation_accuracy':result.get('validation',{}).get('accuracy'),'exit_code':proc.returncode}
        return {'job_id':job['job_id'],'status':'process_error','exit_code':proc.returncode}
    failures=[];done=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,j):j for j in pending}
        for f in concurrent.futures.as_completed(futures):
            r=f.result();done+=1
            r.update(done=done,remaining=len(pending)-done,queue_seconds=time.perf_counter()-start)
            print(json.dumps(r),flush=True)
            if r['status']!='completed':failures.append(r)
    print(json.dumps({'queue_finished':True,'completed_or_failed':done,'failures':failures,'wall_seconds':time.perf_counter()-start}),flush=True)
    return 1 if failures else 0
if __name__=='__main__': sys.exit(main())
