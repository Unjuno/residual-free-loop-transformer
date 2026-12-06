"""Separate forward information and backward adjoints on the fixed 1->8 edge.
A/B exact controls are inherited, new modes: forwardonly, backwardonly.
No test or adaptive selection. Use original task, seed and 1500-update protocol.
"""
import argparse, itertools, hashlib, json, multiprocessing as mp, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import pilot
OriginalModel=pilot.Model
class Edge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,b):
        ctx.b=b
        return x*a if a else torch.zeros_like(x)
    @staticmethod
    def backward(ctx,g):
        return g*ctx.b,None,None

class FactorModel(OriginalModel):
    def __init__(self,top,resid,mode):
        assert top=='B' and mode in ('forwardonly','backwardonly','joint','neither')
        super().__init__(top,resid,mode)
        self.a,self.b={'forwardonly':(.5,0.),'backwardonly':(0.,.5),'joint':(.5,.5),'neither':(0.,0.)}[mode]
    def forward(self,b,capture=False):
        src,dst,start,bits,_=b
        x=torch.cat([self.src(src)+self.dst(dst)+self.role.weight[0],(self.src(start)+self.hop(bits)+self.role.weight[1])[:,None]],1)
        self.saved_edges={};self.input_state=x
        if capture:x.retain_grad()
        for i,op in enumerate(self.ops,1):
            y=op(x,self.mask)
            if self.resid:y=y+x
            if i==1:
                v=Edge.apply(y,self.a,self.a if self.mode in ('native','exact') else self.b)
                self.saved_edges[1,8]=v
                if capture:v.retain_grad()
            if i==8:y=y+self.saved_edges[1,8]
            x=y
        return self.head(self.norm(x[:,-1]))

def preflight():
    pilot.worker(); rows=[]
    for task,seed,r in itertools.product(pilot.TASKS,pilot.SEEDS,(0,1)):
        b=pilot.sample(np.random.default_rng(700000+seed),pilot.BATCH,task)
        torch.manual_seed(seed); a=OriginalModel('A',r,'exact'); torch.manual_seed(seed); c=OriginalModel('B',r,'exact')
        for mode,ref in [('neither',a),('backwardonly',a),('forwardonly',c),('joint',c)]:
            torch.manual_seed(seed); m=FactorModel('B',r,mode); assert pilot.digest(m.parameters())==pilot.digest(ref.parameters())
            z,g,_=pilot.grad(ref,b,'exact'); zz,gg,_=pilot.grad(m,b,'exact'); zmod,gmod,_=pilot.grad(m,b,mode)
            rel=float((g-gg).norm()/g.norm().clamp_min(1e-30)); assert torch.equal(z,zz) and torch.equal(z,zmod) and rel<1e-6
            if mode in ('joint','neither'):assert float((g-gmod).norm()/g.norm().clamp_min(1e-30))<1e-6
            rows.append(dict(task=task,seed=seed,local=r,mode=mode,forward_bitwise=True,exact_grad_relative_error=rel,modified_cos=float(F.cosine_similarity(g,gmod,dim=0)),modified_relative_error=float((g-gmod).norm()/g.norm().clamp_min(1e-30))))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='factor1500');p.add_argument('--workers',type=int,default=1);p.add_argument('--audit-only',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True)
    audit=preflight(); (out/'preflight.json').write_text(json.dumps(audit,indent=2)+'\n'); print('preflight',len(audit),'max_error',max(x['exact_grad_relative_error'] for x in audit),flush=True)
    if a.audit_only:return
    pilot.Model=FactorModel
    jobs=[(task,seed,'B',r,mode,1500,str(out)) for seed,task,r,mode in itertools.product(pilot.SEEDS,pilot.TASKS,(0,1),('forwardonly','backwardonly'))]
    lock={'jobs':jobs,'mode_coefficients':{'forwardonly':[.5,0.],'backwardonly':[0.,.5]},'edge':[1,8],'reused_controls':['A=(0,0)','B=(.5,.5)'],'source_sha256':hashlib.sha256(Path(pilot.__file__).read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'test':'not generated','workers':a.workers,'threads_per_worker':1,'note':'same original seed/data, exploratory; receiver adjoints in diagnostic edge_norms are BEFORE multiplying a/b; unlike pilot edge_norms. Exact adjoint at same forward coefficients used for gradient comparison.'}
    p=out/'protocol.json';s=json.dumps(lock,indent=2)+'\n';
    if p.exists():assert p.read_text()==s
    else:p.write_text(s)
    def pending(j):
        task,seed,t,r,m,steps,out=j; f=Path(out)/f'{task}_{seed}_{t}_{r}_{m}.json'
        if not f.exists():return True
        rr=json.loads(f.read_text());assert rr['steps']==steps and rr['weights_sha256']==hashlib.sha256(f.with_suffix('.pt').read_bytes()).hexdigest();return False
    todo=[j for j in jobs if pending(j)];start=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=pilot.worker) as pool:
        for i,row in enumerate(pool.imap_unordered(pilot.run,todo),1):print(i,len(todo),row['task'],row['seed'],row['resid'],row['mode'],row.get('val'),row.get('ood_val'),flush=True)
    result={'planned':len(jobs),'completed':len(jobs)-sum(pending(j) for j in jobs),'wall_seconds_this_invocation':time.perf_counter()-start,'test_generated':False}
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':main()
