"""Posthoc frozen rank-matched direction screen, not a training selection or Test."""
import io,hashlib,itertools,json,statistics as st,zipfile
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,residual_feedback as rf,fast_directional as fast,path_grid as pg
PRIOR=Path('/mnt/data/global_feedback_train_20261208_full.zip')
MODES=('degree3','raw_gradient','other_batch','random')

def new_basis(d,raw,corr,ps,gr,opt,seed):
    # Same six eligible groups as degree3; each yields at most one extra direction.
    D,a,labels=pg.basis(d,None,ps,gr,opt);ds=list(D);aa=list(a);ls=list(labels);rng=np.random.default_rng(seed)
    for j,ids in enumerate(gr[:6]):
        i=next(k for k,q in enumerate(labels) if q==[j,0]);e=torch.cat([D[i][p].flatten() for p in ids]).double();e=e/e.norm()
        v=torch.cat([raw[p].double().flatten() for p in ids]) if raw is not None else torch.from_numpy(rng.normal(size=e.numel()))
        v=v-e*(v@e);nv=float(v.norm());assert nv>1e-20;v=v/nv;direction=[torch.zeros_like(p) for p in ps]
        for p,x in zip(ids,v.float().split([ps[i].numel() for i in ids])):direction[p]=x.reshape_as(ps[p])
        ds.append(tuple(direction));aa.append(0.);ls.append([j,1])
    return ds,np.asarray(aa),ls

def main():
    pilot.worker();rows=[]
    lock=dict(note='posthoc frozen screen; after degree3 diagnostic, before any new full training results used for candidate choice; no training, Test or model selection',prior_archive_sha256=pg.sha(PRIOR),modes=MODES,seeds=[2026121900,2026121901],stages=['initial','final'],task=pilot.TASKS,probe='same train/cal/hold as direction_audit; separate candidate auxiliary batch kind13; fixed random seed s+77',n_extra=6,base='fresh AdamW first-step displacement from two-hop gradient',score='16 projected GGN iterations on train or cal; original AdamW guard on score batch, hold diagnostic only',sources={p:pg.sha(p) for p in ('basis_screen.py','path_grid.py','pilot.py','train_feedback.py','residual_feedback.py','fast_directional.py')})
    Path('basis_screen_protocol.json').write_text(json.dumps(lock,indent=2)+'\n')
    with zipfile.ZipFile(PRIOR) as z,sdpa_kernel(SDPBackend.MATH):
        for t,s,stage in itertools.product(pilot.TASKS,(2026121900,2026121901),('initial','final')):
            m,n,ps,gr=tf.setup(s);key=f'guarded/{t}_{s}_two';rec=json.loads(z.read(key+'.json'));raw=z.read(key+'.pt');assert hashlib.sha256(raw).hexdigest()==rec['weights_sha256'];assert pilot.digest(ps)==rec['initial']
            if stage=='final':m.load_state_dict(torch.load(io.BytesIO(raw),weights_only=True))
            initial=pilot.digest(ps);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);train,cal,hold,aux=[pg.sample(t,s,9999,k) for k in (10,11,12,13)];old=[p.detach().clone() for p in ps];zz,l,gs,corr,_=pg.expanded(m,train,ps,gr);_,_,other,_=rf.local(m,aux,ps,gr,2)
            for p,g in zip(ps,gs):p.grad=g
            torch.nn.utils.clip_grad_norm_(ps,1.);opt.step();exact=[p.detach().clone() for p in ps];d=tuple(p.detach()-w for p,w in zip(ps,old));r=pg.norm(d);base=[pg.ce(m,b) for b in (train,cal,hold)];pg.restore(ps,old);G=[];logits=[]
            for b in (train,cal,hold):
                q=m(b);G.append(torch.cat([v.double().flatten() for v in torch.autograd.grad(F.cross_entropy(q,b[-1]),ps)]));logits.append(q.detach())
            # Same diagonal preconditioner for degree3 and the independent-batch direction.
            auxpre=tuple(-g.double()/((opt.state[p]['exp_avg_sq'].double()/(1-.999**float(opt.state[p]['step']))).sqrt()+1e-8) for p,g in zip(ps,other))
            choices=[('rank1',pg.basis(d,None,ps,gr,opt)),('degree3',pg.basis(d,corr,ps,gr,opt)),('raw_gradient',new_basis(d,tuple(-g for g in gs),None,ps,gr,opt,s+77)),('other_batch',new_basis(d,auxpre,None,ps,gr,opt,s+77)),('random',new_basis(d,None,None,ps,gr,opt,s+77))]
            for mode,(D,a0,labels) in choices:
                M=torch.stack([torch.cat([v.double().flatten() for v in x]) for x in D]);orth=float((M@M.T-torch.eye(len(M),dtype=torch.float64)).abs().max());assert orth<2e-6 and len(D)==(10 if mode=='rank1' else 16)
                projs=[float((M@g).norm()/g.norm()) for g in G];metrics={}
                for idx,b in enumerate((train,cal)):
                    bb,H,_,_=fast.directional(m,b,n,ps,D,logits[idx]);a,hist=pg.solve(bb,H,a0,r);delta=tuple(sum(float(c)*v for c,v in zip(a,ds)) for ds in zip(*D));pg.restore(ps,[w+v for w,v in zip(old,delta)]);cand=[pg.ce(m,x) for x in (train,cal,hold)];accept=cand[idx]<base[idx]-1e-7;metrics[('train','cal')[idx]]=dict(accept=accept,hold_delta=cand[2]-base[2],retained_hold_delta=cand[2]-base[2] if accept else 0.,deltas=[x-y for x,y in zip(cand,base)]);pg.restore(ps,old)
                assert pilot.digest(ps)==initial;rows.append(dict(task=t,seed=s,stage=stage,mode=mode,projection=projs,orth_error=orth,metrics=metrics,n_dirs=len(D)))
    summary=[]
    for stage,mode in itertools.product(('initial','final'),('rank1',)+MODES):
        g=[x for x in rows if x['stage']==stage and x['mode']==mode];summary.append(dict(stage=stage,mode=mode,hold_projection_median=st.median(x['projection'][2] for x in g),train_selected_hold_wins=sum(x['metrics']['train']['retained_hold_delta']<0 for x in g),cal_selected_hold_wins=sum(x['metrics']['cal']['retained_hold_delta']<0 for x in g),train_selected_hold_median=st.median(x['metrics']['train']['retained_hold_delta'] for x in g),cal_selected_hold_median=st.median(x['metrics']['cal']['retained_hold_delta'] for x in g)))
    out=dict(states=8,shadow_steps=8,retained_updates=0,local_vjps=8*(43+26),full_bp_calls=24,jvp_directions=sum(x['n_dirs']*2 for x in rows),trial_updates=len(rows)*2,rows=rows,summary=summary)
    Path('basis_screen.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
