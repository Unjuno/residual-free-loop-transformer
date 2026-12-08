"""Frozen diagnostic of rank expansion; prior weights, fresh AdamW first-step state, no retained updates."""
import hashlib,io,itertools,json,zipfile,statistics as st
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,fast_directional as fast,path_grid as pg
PRIOR=Path('/mnt/data/global_feedback_train_20261208_full.zip')

def main():
    pilot.worker();rows=[]
    with zipfile.ZipFile(PRIOR) as z,sdpa_kernel(SDPBackend.MATH):
        manifest=json.loads(z.read('SHA256SUMS.json'))
        for t,s,stage in itertools.product(pilot.TASKS,(2026121900,2026121901),('initial','final')):
            m,n,ps,gr=tf.setup(s);key=f'guarded/{t}_{s}_two';rec=json.loads(z.read(key+'.json'));raw=z.read(key+'.pt');assert hashlib.sha256(raw).hexdigest()==manifest[key+'.pt']==rec['weights_sha256'];assert pilot.digest(ps)==rec['initial']
            if stage=='final':m.load_state_dict(torch.load(io.BytesIO(raw),weights_only=True))
            initial=pilot.digest(ps);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);train,cal,hold=[pg.sample(t,s,9999,k) for k in (10,11,12)];old=[p.detach().clone() for p in ps];zz,l,gs,corr,_=pg.expanded(m,train,ps,gr)
            for p,g in zip(ps,gs):p.grad=g
            torch.nn.utils.clip_grad_norm_(ps,1.);opt.step();d=tuple(p.detach()-w for p,w in zip(ps,old));pg.restore(ps,old);D,a0,labels=pg.basis(d,corr,ps,gr,opt);idx=[i for i,(_,j) in enumerate(labels) if j==0];M=torch.stack([torch.cat([x.double().flatten() for x in v]) for v in D]);orth=float((M@M.T-torch.eye(len(M),dtype=torch.float64)).abs().max());assert orth<2e-6
            r=pg.norm(d);metrics={}
            for name,b in [('train',train),('cal',cal),('hold',hold)]:
                zz=m(b);g=torch.autograd.grad(F.cross_entropy(zz,b[-1]),ps);G=torch.cat([x.double().flatten() for x in g]);proj=(M@G);bb,H,_,_=fast.directional(m,b,n,ps,D,zz.detach());err=float(np.max(np.abs(bb-proj.numpy())));rel=err/max(float(proj.abs().max()),1e-12); print(t,s,stage,name,'err',err,'rel',rel,'max',float(proj.abs().max()),flush=True)
                metrics[name]=dict(rank1_projection_fraction=float(proj[idx].norm()/G.norm()),rank2_projection_fraction=float(proj.norm()/G.norm()),jvp_error=err,jvp_relative_max_error=rel,absolute_gate_pass=err<2e-5)
            assert pilot.digest(ps)==initial
            rows.append(dict(task=t,seed=s,stage=stage,n_dirs=len(D),gram_max_error=orth,metrics=metrics))
    out=dict(note='v1 aborted on absolute threshold 2e-5; rerun records absolute and scale-relative errors without changing training implementation or dropping states',states=len(rows),shadow_adamw_steps=len(rows),retained_updates=0,full_bp_calls=3*len(rows),jvp_directions=sum(3*r['n_dirs'] for r in rows),max_gram_error=max(r['gram_max_error'] for r in rows),max_jvp_abs_error=max(r['metrics'][b]['jvp_error'] for r in rows for b in ('train','cal','hold')),rows=rows)
    Path('direction_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
    for stage in ('initial','final'):
        for b in ('train','cal','hold'):
            g=[r['metrics'][b] for r in rows if r['stage']==stage];print(stage,b,st.median(r['rank1_projection_fraction'] for r in g),st.median(r['rank2_projection_fraction'] for r in g))
if __name__=='__main__':main()
