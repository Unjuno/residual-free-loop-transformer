"""Synthetic L1 workload, not a JRGO evaluation.
Before running: two fixed seeds, 96 examples each, train/val/test=56/20/20.
Each sequence has six tokens of width eight. A fixed token MLP and fixed causal
attention read the final position and produce eight features. Match each branch's
training RMS to the skip; freeze that scale. Compare h=F(x)+alpha*x_last.
Only an intercept and ridge head are trained (lambda=0.01, no intercept penalty).
Choose alpha on validation MSE only, then report held-out MSE for chosen, 0, 1,
and the other architecture's selected alpha without retuning on the target.
Common teachers: last-token projection, prefix-mean projection, shuffled prefix
labels (permutation fixed across models). This is a falsification screen, not a
claim about trained models, all architectures, or statistical significance.
"""
import json
import numpy as np

grid=(0.,.25,.5,1.,2.)
def softmax(z):
    e=np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)
def run(seed):
    r=np.random.default_rng(seed)
    X=r.normal(size=(96,6,8)); T=X[:,-1]
    W=[r.normal(size=(8,8))/np.sqrt(8) for _ in range(5)]
    scope={'mlp':np.tanh(T@W[0])@W[1],
           'attention':(softmax(((T@W[2])[:,None,:]*(X@W[3])).sum(-1)/np.sqrt(8))[:,None,:]@ (X@W[4]))[:,0,:]}
    w=r.normal(size=8)/np.sqrt(8)
    y_prefix=X[:,:-1].mean(1)@w+r.normal(scale=.05,size=96)
    y_skip=T@w+r.normal(scale=.05,size=96)
    y_shuffle=r.permutation(y_prefix)
    out={}
    for k,y in [('prefix',y_prefix),('skip',y_skip),('shuffled',y_shuffle)]:
        rows={}
        for name,branch in scope.items():
            F=branch*np.sqrt(np.mean(T[:56]**2)/np.mean(branch[:56]**2))
            errs=[]
            for a in grid:
                H=np.column_stack((np.ones(96),F+a*T)); A=H[:56]
                penalty=np.diag([0.]+[.01]*8)
                beta=np.linalg.solve(A.T@A+penalty,A.T@y[:56])
                pe=H@beta-y
                errs.append((float(np.mean(pe[56:76]**2)),float(np.mean(pe[76:]**2))))
            j=min(range(len(grid)),key=lambda i:(errs[i][0],i))
            rows[name]=(j,errs)
        out[k]={}
        for name,(j,e) in rows.items():
            z=rows['attention' if name=='mlp' else 'mlp'][0]
            out[k][name]={'alpha':grid[j],'mse':round(e[j][1],6),'no_skip':round(e[0][1],6),
                          'standard':round(e[3][1],6),'transfer_alpha':grid[z],'transfer':round(e[z][1],6)}
    return out
print(json.dumps({str(i):run(i) for i in (12,71)},sort_keys=True))
