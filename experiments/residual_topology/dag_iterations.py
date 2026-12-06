"""Finite DAG adjoint propagation audit; FP64 linear model, no neural training."""
import itertools, json
from pathlib import Path
import numpy as np
from pilot import EDGES, SEEDS, ALPHA

def mat(top,resid,seed):
    rng=np.random.default_rng(seed); n=8; d=4; W=np.zeros((n*d,n*d)); M=np.zeros_like(W)
    for j in range(1,n):
        W[j*d:(j+1)*d,(j-1)*d:j*d]=rng.normal(0,0.4,(d,d))+resid*np.eye(d)
    for s,t in EDGES[top]: M[(t-1)*d:t*d,(s-1)*d:s*d]=ALPHA*np.eye(d)
    return W,M,rng.normal(size=n*d),rng.normal(size=d)

def check():
    rows=[]; eye=np.eye(32)
    for top,r,seed in itertools.product(EDGES,(0,1),SEEDS):
        W,M,theta,target=mat(top,r,seed); J=W+M; inv=np.linalg.solve(eye-J,eye); h=inv@theta
        err=h[-4:]-target; b=np.r_[np.zeros(28),err]; exact=inv.T@b
        assert np.max(np.abs(np.linalg.matrix_power(J,8)))==0
        loss=lambda t: .5*np.linalg.norm((inv@t)[-4:]-target)**2
        modes=['exact'] if top=='A' else ['exact','gain2']+(['mean'] if top=='C' else [])
        for mode in modes:
            T=W+M*({'exact':1,'gain2':2,'mean':1/3}[mode]); v=np.zeros(32)
            for k in range(1,9):
                v=b+T.T@v
                if k not in (1,2,3,4,8): continue
                assert np.linalg.norm(v)>0
                cosine=float(exact@v/(np.linalg.norm(exact)*np.linalg.norm(v))); rel=float(np.linalg.norm(v-exact)/np.linalg.norm(exact))
                delta=float(loss(theta-0.001*v/np.linalg.norm(v))-loss(theta))
                rows.append(dict(top=top,resid=r,seed=seed,mode=mode,k=k,rel=rel,cos=cosine,delta=delta))
                if mode=='exact' and k==8: assert rel<1e-12
    return rows
if __name__=='__main__':
    rows=check(); out=Path('dag_iterations.json'); assert not out.exists(); out.write_text(json.dumps(rows,indent=2));
    print('n',len(rows),'exact_k8_max_rel',max(x['rel'] for x in rows if x['mode']=='exact' and x['k']==8),'modified_k8_min_cos',min(x['cos'] for x in rows if x['mode']!='exact' and x['k']==8),'max_delta',max(x['delta'] for x in rows))
    for m,k in itertools.product(('exact','gain2','mean'),(1,2,3,4,8)):
        a=[x for x in rows if x['mode']==m and x['k']==k]; print(m,k,len(a),np.median([x['rel'] for x in a]),min(x['cos'] for x in a))
