"""Frozen checkpoint diagnostics; synthetic probe train/validation independent of training.
Analyze each recorded single-edge model + prior A/B; never touch Test.
"""
import argparse, itertools, json, hashlib, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import pilot
from single_edge import EDGES

@torch.no_grad()
def states(m,b,omit=False):
    src,dst,start,bits,_=b
    x=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1)
    hs=[x]
    for i,op in enumerate(m.ops,1):
        y=op(x,m.mask)
        if m.resid:y=y+x
        if not omit:
            for s,t in m.edges:
                if t==i:y=y+pilot.ALPHA*hs[s]
        hs.append(y);x=y
    return m.head(m.norm(x[:,-1])),hs

@torch.no_grad()
def probe(m,btr,bval):
    ztr,htr=states(m,btr); zv,hv=states(m,bval)
    ys=F.one_hot(btr[-1],num_classes=16).double()
    rows=[]
    for i,(a,b) in enumerate(zip(htr,hv)):
        # Independent supervised linear probe of target from query vector; bias and standardized features.
        # Ridge penalty dimensionless after standardization. Fixed alpha=1, no hyperparameter search.
        a=a[:,-1].double(); bq=b[:,-1].double(); mean=a.mean(0); std=a.std(0,unbiased=False).clamp_min(1e-8)
        a=(a-mean)/std; bq=(bq-mean)/std; a=torch.cat([a,torch.ones(len(a),1,dtype=a.dtype)],1);bq=torch.cat([bq,torch.ones(len(bq),1,dtype=bq.dtype)],1)
        penalty=torch.eye(a.shape[1],dtype=a.dtype);penalty[-1,-1]=0
        w=torch.linalg.solve(a.T@a+penalty,a.T@ys); pred=(bq@w).argmax(-1)
        # Across-token feature dispersion, normalized by total state energy. Rank via entropy of singular values.
        h=b[:64].double(); sv=torch.linalg.svdvals(h); p=sv/sv.sum(-1,keepdim=True).clamp_min(1e-30)
        er=torch.exp(-(p*p.clamp_min(1e-30).log()).sum(-1)).mean()
        edge=h[:,:-1]; disp=((edge-edge.mean(1,keepdim=True)).square().sum((1,2))/edge.square().sum((1,2)).clamp_min(1e-30)).mean()
        rows.append(dict(node=i,probe_correct=int((pred==bval[-1]).sum()),probe_n=len(pred),effective_rank=float(er),edge_dispersion=float(disp)))
    loss=float(F.cross_entropy(zv,bval[-1])); ab=float(F.cross_entropy(states(m,bval,True)[0],bval[-1]))-loss
    return rows,ab

def inspect(m,btr,bval):
    # Chunk frozen evaluation, use small deterministic batches. No training graph stored.
    return probe(m,btr,bval)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--out',default='checkpoint_diagnostics');a=p.parse_args()
    pilot.worker();out=Path(a.out);out.mkdir(exist_ok=True);prior=Path(a.prior)
    paths=list(Path('single1500').glob('*.pt'))+list((prior/'baseline1500').glob('*_A_*.pt'))+list((prior/'topology1500').glob('*_B_*.pt'))
    for w in sorted(paths):
        rec=json.loads(w.with_suffix('.json').read_text());t,s,k,r=(rec[x] for x in ('task','seed','top','resid'));path=out/(w.stem+'.json')
        if path.exists():continue
        assert rec['steps']==1500 and rec['failure'] is None and hashlib.sha256(w.read_bytes()).hexdigest()==rec['weights_sha256']
        btr=pilot.sample(np.random.default_rng(2026120711),256,t);bval=pilot.sample(np.random.default_rng(2026120712),256,t)
        torch.manual_seed(s);m=pilot.Model(k,r,'native');assert pilot.digest(m.parameters())==rec['initial']
        initial,ab0=inspect(m,btr,bval);m.load_state_dict(torch.load(w,weights_only=True));final,ab1=inspect(m,btr,bval)
        edge=m.edges[0] if m.edges else None
        route=[i for i in range(1,9) if not edge or i<=edge[0] or i>edge[1]]
        row=dict(task=t,seed=s,top=k,local=r,edge=edge,min_serial_ops=len(route),min_attention_on_shortcut=sum(i%2 for i in route),initial=initial,final=final,initial_ablation_delta=ab0,final_ablation_delta=ab1,weight_hash=rec['weights_sha256'],probe_train_seed=2026120711,probe_val_seed=2026120712)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(path)
    print('diagnosed',len(list(out.glob('*.json'))),flush=True)
if __name__=='__main__':main()
