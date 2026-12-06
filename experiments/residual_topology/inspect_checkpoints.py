"""Post-hoc intervention on all 48 exact 1500-step models; validation only."""
import glob, json, itertools
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import pilot

def encode(m,b):
    src,dst,start,bits,_=b
    return torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1)

def forward(m,x,omit=None):
    states={}
    for i,op in enumerate(m.ops,1):
        y=op(x,m.mask)
        if m.resid:y=y+x
        for s,t in m.edges:
            if t==i and (s,t)!=omit:y=y+pilot.ALPHA*states[s]
        states[i]=x=y
    return m.head(m.norm(x[:,-1])),states

def inspect(m,b):
    with torch.no_grad():
        x=encode(m,b); logits,states=forward(m,x); loss=float(F.cross_entropy(logits,b[-1]))
        rank={}
        for i in (1,8):
            sv=torch.linalg.svdvals(states[i].double()); p=sv/sv.sum(-1,keepdim=True).clamp_min(1e-30)
            rank[str(i)]=float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum(-1)).mean())
        ablation={f'{s}->{t}':float(F.cross_entropy(forward(m,x,(s,t))[0],b[-1]))-loss for s,t in m.edges}
        redundancy=[]
        for a,c in itertools.combinations(m.edges,2):
            xa,xc=states[a[0]].flatten(),states[c[0]].flatten(); redundancy.append(float(F.cosine_similarity(xa,xc,dim=0)))
    x=x[:1].detach().requires_grad_(True); z,_=forward(m,x); J=torch.stack([torch.autograd.grad(z[0,i],x,retain_graph=i<15)[0][0,-1] for i in range(16)])
    singular=torch.linalg.svdvals(J.double()); return dict(loss=loss,rank=rank,ablation=ablation,source_cos=redundancy,query_logit_singular_values=singular.tolist())

if __name__=='__main__':
    pilot.worker(); records=[]
    for d in ('baseline1500','topology1500'):
        for p in sorted(Path(d).glob('*.pt')):
            r=json.loads(p.with_suffix('.json').read_text()); task,seed,top,resid=[r[k] for k in ('task','seed','top','resid')]
            b=pilot.sample(np.random.default_rng(2026120701),128,task); torch.manual_seed(seed); m=pilot.Model(top,resid,'native'); assert pilot.digest(m.parameters())==r['initial']
            initial=inspect(m,b); m.load_state_dict(torch.load(p,weights_only=True)); final=inspect(m,b)
            records.append(dict(task=task,seed=seed,top=top,resid=resid,initial=initial,final=final))
    out=Path('checkpoint_diagnostics.json'); assert not out.exists();out.write_text(json.dumps(records,indent=2)); print('records',len(records))
    for task,top,resid in itertools.product(pilot.TASKS,pilot.EDGES,(0,1)):
        g=[r for r in records if (r['task'],r['top'],r['resid'])==(task,top,resid)]; assert len(g)==3
        print(task,top,resid,'rank8',*[round(np.mean([r[k]['rank']['8'] for r in g]),3) for k in ('initial','final')],'final_ablation', {e:round(np.mean([r['final']['ablation'][e] for r in g]),4) for e in g[0]['final']['ablation']},'query_svmax',*[round(np.mean([r[k]['query_logit_singular_values'][0] for r in g]),6) for k in ('initial','final')])
