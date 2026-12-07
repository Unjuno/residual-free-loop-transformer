"""Separate literature-motivated orthogonal residual control, no norm cap."""
import itertools,json,multiprocessing as mp,time
from pathlib import Path
import torch
import pilot,selective as s
class OrthModel(s.Model):
    def forward(self,b,capture=False):
        src,dst,start,bits,_=b
        x=torch.cat([self.src(src)+self.dst(dst)+self.role.weight[0],(self.src(start)+self.hop(bits)+self.role.weight[1])[:,None]],1)
        for op in self.ops:
            u=op(x,self.mask);x=x+(u-x*((u*x).sum(-1,keepdim=True)/(x.square().sum(-1,keepdim=True)+1e-8)))
        return self.head(self.norm(x[:,-1]))
if __name__=='__main__':
    s.Model=OrthModel;jobs=list(itertools.product(s.TASKS,s.SEEDS,('orth_only',)))
    lock=dict(jobs=jobs,steps=s.STEPS,selection='literature control added after primary lock, same seeds/data; not independent confirmation',workers=1,source_sha256={p:s.sha(p) for p in ('pilot.py','selective.py','orth_control.py')},test='not generated')
    Path('orth_protocol.json').write_text(json.dumps(lock,indent=2)+'\n');start=time.perf_counter()
    with mp.get_context('fork').Pool(1,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(s.run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['curve'][-1] if r['curve'] else None,r['failure'],flush=True)
    print('wall',time.perf_counter()-start,flush=True)
