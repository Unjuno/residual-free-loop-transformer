import json
import numpy as np
ARCH = "ORDER"
SEEDS = (31,47)
MODES = ("fixed","shared","layer","gain")
STEPS = 72
DIM = 4
def datasets(seed):
    rng=np.random.default_rng(seed)
    rows=[[],[],[],[]]
    seen=set()
    for n in (4,6,8,10):
        quotas=[(0,12,None),(1,4,None),(2,4,None)] if n<8 else [(3,16,True),(3,16,False)]
        for split,quota,adj in quotas:
            for _ in range(quota):
                for trial in range(1000):
                    i,j=sorted(rng.choice(n,size=2,replace=False).tolist())
                    if adj is not None and (j-i==1)!=adj:continue
                    fillers=tuple(rng.integers(0,2,size=n-2).tolist())
                    key=(n,i,j,fillers)
                    if key not in seen:
                        seen.add(key)
                        break
                else:raise RuntimeError("unique pair not found")
                for y in (0,1):
                    x=np.zeros((10,DIM)); x[:n,1]=1
                    x[i,0],x[j,0]=((-1,1) if not y else (1,-1))
                    if ARCH=="ORDER":
                        x[:n,2]=np.arange(n)*x[:n,0]
                    idx=[k for k in range(n) if k not in (i,j)]
                    x[idx,3]=np.array(fillers)*2-1
                    rows[split].append((x,y))
    out=[(np.array([x for x,y in row]),np.array([y for x,y in row])) for row in rows]
    if ARCH=="BAG":
        for x,y in out:
            assert np.array_equal(x.sum(1)[::2],x.sum(1)[1::2])
            assert np.all(y[::2]+y[1::2]==1)
    return out
def forward(p,x,mode):
    W=p[0]; head=p[1]; b=p[2]; raw=p[3]
    g=np.full(3,.5) if mode=="fixed" else (np.repeat(raw[0],3) if mode=="shared" else raw)
    skip=np.full(3,.5) if mode=="gain" else 1-g
    m=x[:,:,1]
    m=m/m.sum(1)[:,None]
    token=False
    h=x.reshape((-1,DIM)) if token else np.einsum('bt,btd->bd',m,x)
    tape=[]
    for i in range(3):
        f=np.tanh(h@W[i])
        tape.append((h,f))
        h=skip[i]*h+g[i]*f
    h_out=np.einsum('bt,btd->bd',m,h.reshape(x.shape)) if token else h
    return h_out@head+b,(h_out,tape,g,skip,m if token else None)
def objective(p,data,mode,grad=False):
    x,y=data
    z,(h,tape,g,skip,m)=forward(p,x,mode)
    ce=float(np.mean(np.logaddexp(0,z)-y*z))
    if not grad:return ce,float(np.mean((z>0)==y))
    dz=(1/(1+np.exp(-np.clip(z,-40,40)))-y)/len(y)
    head_grad=h.T@dz
    back=dz[:,None]*p[1][None,:]
    if m is not None:back=(back[:,None,:]*m[:,:,None]).reshape((-1,DIM))
    Wg=np.zeros_like(p[0])
    gg=np.zeros(3)
    for i in (2,1,0):
        base,f=tape[i]
        gg[i]=np.sum(back*(f if mode=="gain" else f-base))
        delta=g[i]*back*(1-f*f)
        Wg[i]=base.T@delta
        back=skip[i]*back+delta@p[0][i].T
    rgrad=np.zeros_like(p[3]) if mode=="fixed" else (np.array([gg.sum()]) if mode=="shared" else gg)
    return ce,[Wg,head_grad,np.array(dz.sum()),rgrad]
def learn(initial,train,mode,check):
    p=[v.copy() for v in initial]+[np.full(1 if mode in ("fixed","shared") else 3,.5)]
    if check:
        _,grads=objective(p,train,mode,True)
        for idx,key in [(0,(0,0,0)),(3,0)]:
            v=p[idx][key]
            e=1e-6
            p[idx][key]=v+e; a=objective(p,train,mode)[0]
            p[idx][key]=v-e; b=objective(p,train,mode)[0]
            p[idx][key]=v
            assert abs((a-b)/(2*e)-grads[idx][key])<3e-7
    m=[np.zeros_like(v) for v in p];v=[np.zeros_like(w) for w in p]
    for t in range(1,STEPS+1):
        _,grad=objective(p,train,mode,True)
        for i,a in enumerate(grad):
            m[i]=.9*m[i]+.1*a
            v[i]=.99*v[i]+.01*a*a
            p[i]-=.022*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.99**t))+1e-8)
        if mode!="fixed":p[3]=np.clip(p[3],.1,.9)
    return p
def main():
    rows=[]
    for seed in SEEDS:
        tr,va,te,oo=datasets(seed)
        rng=np.random.default_rng(seed+1230)
        w=[rng.normal(size=(3,DIM,DIM))*.35,rng.normal(size=DIM)*.3,np.array(0.)]
        model=learn(w,tr,"fixed",True)
        v=objective(model,va,"fixed")
        row={"seed":seed,"sizes":[len(q[1]) for q in (tr,va,te,oo)],"fixed_validation":v,"comparisons":{}}
        if ARCH=="BAG":
            row["invariant_accuracy"]=[objective(model,q,"fixed")[1] for q in (va,te,oo)]
            assert row["invariant_accuracy"]==[.5,.5,.5]
        if ARCH=="ORDER" and v[1]>=.85:
            for mode in MODES:
                p=model if mode=="fixed" else learn(w,tr,mode,True)
                row["comparisons"][mode]={"id":objective(p,te,mode),"ood":objective(p,oo,mode),"coefficients":p[3].tolist()}
        rows.append(row)
    print(json.dumps({"arch":ARCH,"updates":STEPS,"metrics":["cross_entropy","accuracy"],"rows":rows},separators=(',',':')))
for ARCH in ("ORDER","BAG"):
    main()
