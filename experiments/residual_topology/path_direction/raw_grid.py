"""Posthoc rank-matched followup: existing raw two-hop gradient as the extra direction."""
import json,itertools,multiprocessing as mp,os,time
from pathlib import Path
import numpy as np,torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import pilot,train_feedback as tf,residual_feedback as rf,path_grid as pg,basis_screen as bs
MODES=('same_raw2','cal_raw2');SEEDS=pg.SEEDS['addition'];ROOT=Path(__file__).resolve().parent

def raw_expanded(m,b,ps,gr):
    z,l,g,lv=rf.local(m,b,ps,gr,2)
    return z,l,g,g,lv

def raw_basis(d,corr,ps,gr,opt):
    # bs.new_basis calls pg.basis(d,None,...) for rank1, hence preserve original on that path.
    if corr is None:return ORIGINAL_BASIS(d,None,ps,gr,opt)
    return bs.new_basis(d,tuple(-g for g in corr),None,ps,gr,opt,0)
ORIGINAL_BASIS=pg.basis

def setup():
    pg.expanded=raw_expanded;pg.basis=raw_basis;pg.SCORING=MODES

def preflight():
    pilot.worker();rows=[]
    with sdpa_kernel(SDPBackend.MATH):
        for mode in MODES:
            s=SEEDS[0];t='addition';m,n,ps,gr=tf.setup(s);ref,rn,rps,rgr=tf.setup(s);opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01,foreach=False);ro=torch.optim.AdamW(rps,lr=.001,weight_decay=.01,foreach=False);b=pg.sample(t,s,0,3)
            l,gn,lv,bp,j,extra,event,ch=pg.step(m,n,ps,gr,opt,t,s,1,b,mode,force_reject=True);pg.step(ref,rn,rps,rgr,ro,t,s,1,b,'two');assert all(torch.equal(x,y) for x,y in zip(ps,rps));assert all(torch.equal(opt.state[x][k],ro.state[y][k]) for x,y in zip(ps,rps) for k in opt.state[x]);assert lv==26 and j==16 and pg.ce(m,b)==event['original'][0];rows.append(dict(mode=mode,exact_restore=True,local_vjps=lv,jvps=j))
    return rows

def main():
    setup();out=ROOT/'raw_followup';out.mkdir(exist_ok=False);os.chdir(out);Path('runs').mkdir();jobs=list(itertools.product(('addition',),SEEDS,MODES));np.random.default_rng(241210).shuffle(jobs)
    lock=dict(jobs=jobs,seeds=SEEDS,steps=pg.STEPS,period=pg.PERIOD,val=pg.VAL,ood=pg.OOD,base_protocol_sha256=pg.sha(ROOT/'protocol.json'),basis_screen_sha256=pg.sha(ROOT/'basis_screen.json'),sources={f:pg.sha(ROOT/f) for f in ('pilot.py','train_feedback.py','fast_directional.py','residual_feedback.py','path_grid.py','basis_screen.py','raw_grid.py')},policy='posthoc exploratory based on old frozen states; same new primary discovery seeds and validation, not independent; raw negative two-hop gradient orthogonalized against actual AdamW displacement in first six blocks, no additional local VJP; same/cal selection otherwise identical; no Test or pruning',workers=4,threads=1)
    Path('protocol.json').write_text(json.dumps(lock,indent=2)+'\n');pf=preflight();Path('preflight.json').write_text(json.dumps(pf,indent=2)+'\n');print('preflight',pf,flush=True);start=time.perf_counter()
    with mp.get_context('fork').Pool(4,initializer=pilot.worker) as pool:
        for i,r in enumerate(pool.imap_unordered(pg.run,jobs),1):print(i,len(jobs),r['task'],r['seed'],r['mode'],r['steps'],r['failure'],r['curve'][-1] if r['curve'] else None,flush=True)
    print('wall',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
