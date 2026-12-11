import json, numpy as np
D=5
def net(x,r,mat,top):
    # Scalar gates on nonlinear residual branches. Sensitivities use forward AD.
    h=x; j=np.zeros((3,*x.shape))
    for i in range(3):
        u=h@mat[i]; v=np.tanh(u)
        q=(j@mat[i])*(1-v*v)[None,:,:]
        if top==1 and i==2:
            # Short skip feeding the final nonlinear stage.
            h=h+.35*x
        h=h+r[i]*(v-h); j=(1-r[i])*j+r[i]*q
        j[i]+=v-(h-r[i]*v)/(1-r[i])
    return h,j
def mse(pred,y): return float(np.mean((pred-y)**2))
def fit(x,y,mat,top,mode):
    p=np.full(3 if mode=='layer' else 1,.5 if mode!='gain' else 1.)
    m=np.zeros_like(p); v=m.copy()
    for step in range(1,121):
        r=p if mode=='layer' else np.repeat(p[0] if mode=='shared' else .5,3)
        h,j=net(x,r,mat,top)
        if mode=='gain':
            g=np.array([2*np.mean((p[0]*h-y)*h)])
        else:
            g=2*np.mean(j*(h-y)[None,:,:],axis=(1,2))
            if mode=='shared':g=np.array([g.sum()])
        m=.9*m+.1*g; v=.99*v+.01*g*g
        p-=.035*(m/(1-.9**step))/(np.sqrt(v/(1-.99**step))+1e-8)
        p=np.clip(p,0.01 if mode!='gain' else .05,.99 if mode!='gain' else 3.)
    return p
def main():
    rows=[]
    for top in range(3):
        for seed in [2033,2039,2053]:
            rng=np.random.default_rng(seed)
            mat=rng.normal(size=(3,D,D))*.7
            if top==2:mat[:]=mat[0].copy()
            x0=rng.normal(size=(32,D)); x1=rng.normal(size=(24,D))
            x2=rng.normal(size=(48,D))*np.array([1.8,.6,1,.8,1.3])+.25
            r0=np.array([.22,.63,.84])
            y0,y1,y2=[net(x,r0,mat,top)[0] for x in [x0,x1,x2]]
            h,j=net(x0,np.array([.23,.48,.74]),mat,top)
            r=np.array([.23,.48,.74]); eps=1e-6
            for i in range(3):
                e=np.eye(3)[i]*eps
                fd=(net(x0,r+e,mat,top)[0]-net(x0,r-e,mat,top)[0])/(2*eps)
                assert np.max(np.abs(fd-j[i]))<1e-7
            fixed=min([.22,.35,.5,.65,.84],key=lambda z:mse(net(x1,np.repeat(z,3),mat,top)[0],y1))
            losses=[mse(net(x2,np.repeat(fixed,3),mat,top)[0],y2)]
            for mode in ('gain','shared','layer'):
                p=fit(x0,y0,mat,top,mode)
                r=p if mode=='layer' else np.repeat(p[0] if mode=='shared' else .5,3)
                h=net(x2,r,mat,top)[0]
                losses.append(mse(h*(p[0] if mode=='gain' else 1),y2))
            rows.append([top,seed,fixed,*[float("%.7g"%x) for x in losses]])
    print(json.dumps({"columns":["variant","seed","fixed-grid","fixed-OOD","gain-OOD","shared-OOD","layer-OOD"],"rows":rows}))
main()
