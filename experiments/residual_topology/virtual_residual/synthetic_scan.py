"""Exploratory virtual signals at frozen checkpoints: equal calibration injection energy.
Uses same discovery diagnostic batches as virtual_scan; no independent confirmation/Test.
"""
import argparse,itertools,json,sys,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import virtual_scan as v
FAMILIES=('identity','random_rank1','optimized_rank1','constant_synthetic')
RATIO=.01

@torch.no_grad()
def loss(m,b,edge=None,T=None,c=None):
    src,dst,start,bits,target=b
    x=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1);hs=[x]
    for j,op in enumerate(m.ops,1):
        y=op(x,m.mask)
        if m.resid:y=y+x
        if edge and edge[1]==j:
            y=y+(hs[edge[0]]@T if T is not None else c)
        hs.append(y);x=y
    return float(F.cross_entropy(m.head(m.norm(x[:,-1])),target))

def one(task,seed,stage,prior,pilot):
    torch.manual_seed(seed);m=pilot.Model('A',task=='memory','native');cell='A' if task=='memory' else 'A0';w=prior/'runs'/f'{task}_{seed}_{cell}.pt';r=json.loads(w.with_suffix('.json').read_text());assert v.sha(w)==r['weights_sha256'];assert pilot.digest(m.parameters())==r['initial_sha256']
    if stage=='final':m.load_state_dict(torch.load(w,weights_only=True))
    old=pilot.digest(m.parameters()); bv,bh=[pilot.sample(np.random.default_rng(s),64,task) for s in v.PROBE_SEEDS[1:]];z,L,h,g,d=v.gradients(m,bv);base=float(L.detach());hold=loss(m,bh);assert base==loss(m,bv)
    rng=np.random.default_rng(seed+111);rows=[]
    for i,j in v.EDGES:
        H=h[i].detach().double();D=d[j-1].double();budget=RATIO*float(h[j].detach().double().norm());G=H.reshape(-1,H.shape[-1]).T@D.reshape(-1,D.shape[-1]);U,S,Vh=torch.linalg.svd(G,full_matrices=False)
        a=torch.from_numpy(rng.normal(size=H.shape[-1]));b=torch.from_numpy(rng.normal(size=H.shape[-1]));random=torch.outer(a/a.norm(),b/b.norm())
        for mode,T in [('identity',torch.eye(H.shape[-1],dtype=torch.double)),('random_rank1',random),('optimized_rank1',-torch.outer(U[:,0],Vh[0]))]:
            inj=H@T;T=(T*(budget/float(inj.norm().clamp_min(1e-30)))).float();actual=(H.float()@T).double();ratio=float(actual.norm())/max(float(h[j].detach().double().norm()),1e-30);assert abs(ratio-RATIO)<1e-5
            rows.append(dict(mode=mode,edge=[i,j],ratio=ratio,pred=float((actual*D).sum()),cal=loss(m,bv,(i,j),T=T)-base,hold=loss(m,bh,(i,j),T=T)-hold))
    for j in range(3,9):
        D=d[j-1].double();budget=RATIO*float(h[j].detach().double().norm());c=-D.sum((0,1));c=(c*(budget/(c.norm().clamp_min(1e-30)*np.sqrt(D.shape[0]*D.shape[1])))).float();p=c.double().expand_as(D);ratio=float(p.norm())/max(float(h[j].detach().double().norm()),1e-30);assert abs(ratio-RATIO)<1e-5
        rows.append(dict(mode='constant_synthetic',edge=[None,j],ratio=ratio,pred=float((p*D).sum()),cal=loss(m,bv,(0,j),c=c)-base,hold=loss(m,bh,(0,j),c=c)-hold))
    assert pilot.digest(m.parameters())==old
    chosen={}
    for mode in FAMILIES:
        g=[r for r in rows if r['mode']==mode];s=min(g,key=lambda r:r['cal']);chosen[mode]=dict(edge=s['edge'],cal=s['cal'],hold=s['hold'],selected=s['cal']<0,hold_after_zero_option=s['hold'] if s['cal']<0 else 0.)
    return dict(task=task,seed=seed,stage=stage,rows=rows,chosen=chosen)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=40);a=p.parse_args();prior=Path(a.prior).resolve();out=Path(a.out);out.mkdir(exist_ok=True);sys.path.insert(0,str(prior));import pilot;pilot.worker();torch.set_num_interop_threads(1)
    lock=dict(seeds=v.SEEDS,stages=['initial','final'],tasks=['memory','addition'],probe_seeds=v.PROBE_SEEDS[1:],batch=64,families=FAMILIES,ratio=RATIO,candidates_per_context=69,selection='minimum actual calibration loss per family; zero option; evaluate holdout, no test; same diagnostics as virtual scan; not independent',source_sha256=v.sha(__file__),virtual_sha256=v.sha(v.__file__),pilot_sha256=v.sha(prior/'pilot.py'))
    path=out/'protocol.json';s=json.dumps(lock,indent=2)+'\n'
    if path.exists():assert path.read_text()==s
    else:path.write_text(s)
    st=time.perf_counter();rows=[];todo=0
    for task,seed,stage in itertools.product(lock['tasks'],lock['seeds'],lock['stages']):
        p=out/f'{task}_{seed}_{stage}.json'
        if p.exists():r=json.loads(p.read_text())
        elif todo<a.limit:r=one(task,seed,stage,prior,pilot);p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');todo+=1;print(task,seed,stage,flush=True)
        else:continue
        rows.append(r)
    groups=[]
    for task,stage,mode in itertools.product(lock['tasks'],lock['stages'],FAMILIES):
        g=[r['chosen'][mode] for r in rows if (r['task'],r['stage'])==(task,stage)]
        if g:groups.append(dict(task=task,stage=stage,mode=mode,n=len(g),selected=sum(r['selected'] for r in g),hold_improved=sum(r['hold_after_zero_option']<0 for r in g),hold_worsened=sum(r['hold_after_zero_option']>0 for r in g),median_hold_delta=float(np.median([r['hold_after_zero_option'] for r in g]))))
    result=dict(contexts=len(rows),cases=sum(len(r['rows']) for r in rows),actual_training_updates=0,test_evaluated=0,seconds_this_invocation=time.perf_counter()-st,groups=groups)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
