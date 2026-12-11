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
    for teacher in ('shared','external'):
        for top in range(3):
            for seed in [2033,2039,2053]:
                rng=np.random.default_rng(seed)
                mat=rng.normal(size=(3,D,D))*.7
                if top==2:mat[:]=mat[0].copy()
                x0=rng.normal(size=(32,D)); x1=rng.normal(size=(24,D))
                x2=rng.normal(size=(48,D))*np.array([1.8,.6,1,.8,1.3])+.25
                def predict(x):
                    h=net(x,np.repeat(.63,3),mat,top)[0]
                    if teacher=='external':
                        h=h+.45*x*np.roll(x,1,axis=1)
                    return h
                y0,y1,y2=[predict(x) for x in [x0,x1,x2]]
                g=min([.22,.35,.5,.65,.84],key=lambda z:mse(net(x1,np.repeat(z,3),mat,top)[0],y1))
                losses=[mse(net(x2,np.repeat(g,3),mat,top)[0],y2)]
                gates=[]
                for mode in ('gain','shared','layer'):
                    p=fit(x0,y0,mat,top,mode)
                    r=p if mode=='layer' else np.repeat(p[0] if mode=='shared' else .5,3)
                    h=net(x2,r,mat,top)[0]
                    losses.append(mse(h*(p[0] if mode=='gain' else 1),y2))
                    if mode=='layer':gates=[round(float(v),6) for v in p]
                rows.append([teacher,top,seed,g,*[float("%.7g"%x) for x in losses],gates])
    print(json.dumps({"columns":["teacher","variant","seed","fixed-grid","fixed-OOD","gain-OOD","shared-OOD","layer-OOD","layer-gates"],"rows":rows},separators=(',',':')))
main()
