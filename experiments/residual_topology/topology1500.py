"""Complete all remaining 36 exact-gradient topology cells after baseline calibration."""
import itertools, json, multiprocessing as mp, time, hashlib
from pathlib import Path
import pilot
if __name__=='__main__':
    out=Path('topology1500'); out.mkdir(exist_ok=False)
    jobs=[(t,s,k,r,'exact',1500,str(out)) for t,s,k,r in itertools.product(pilot.TASKS,pilot.SEEDS,('B','C','D'),(0,1))]
    (out/'protocol.json').write_text(json.dumps({'jobs':jobs,'source_sha256':hashlib.sha256(Path('pilot.py').read_bytes()).hexdigest(),'test':'not generated','decision':'exploratory all remaining topology cells; baseline local residual learns memory 2/3, addition 3/3; not a confirmatory protocol'},indent=2))
    start=time.perf_counter(); rows=[]
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for row in pool.imap_unordered(pilot.run,jobs):
            rows.append(row); print(len(rows),row['task'],row['seed'],row['top'],row['resid'],row.get('val'),flush=True)
    groups={}
    for r in rows: groups.setdefault((r['task'],r['seed']),[]).append(r)
    audit={'planned':len(jobs),'completed':sum(r['steps']==1500 and r['failure'] is None for r in rows),'wall_seconds':time.perf_counter()-start,'matched':all(len({(r['initial'],r['stream'],r['params']) for r in g})==1 for g in groups.values()),'test_evaluated':0}
    (out/'audit.json').write_text(json.dumps(audit,indent=2)); print(audit,flush=True)
