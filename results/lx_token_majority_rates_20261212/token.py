import json
import numpy as np
ARCH = "TOKEN_FIRST"
SEEDS = (17,29)
MODES = ("fixed","shared","layer","gain")
STEPS = 72
DIM = 4
def datasets(seed):
    rng = np.random.default_rng(seed)
    rows = [[],[],[],[]]
    for length,a,b in ((3,2,3),(5,10,13),(7,0,0),(9,0,0)):
        pairs = rng.permutation(2 ** (length-1))
        for i,u in enumerate(pairs[:32] if length>5 else pairs):
            j = 3 if length>5 else (0 if i<a else (1 if i<b else 2))
            for v in (int(u),2**length-1-int(u)):
                bits = np.array([(v>>k)&1 for k in range(length)],dtype=float)
                x = np.zeros((9,DIM))
                x[:length,0] = bits*2-1
                x[:length,1] = 1
                rows[j].append((x,int(bits.sum()>length/2)))
    return [(np.array([x for x,y in row]),np.array([y for x,y in row])) for row in rows]
def forward(p,x,mode):
    W=p[0]; head=p[1]; b=p[2]; raw=p[3]
    g=np.full(3,.5) if mode=="fixed" else (np.repeat(raw[0],3) if mode=="shared" else raw)
    skip=np.full(3,.5) if mode=="gain" else 1-g
    m=x[:,:,1]
    m=m/m.sum(1)[:,None]
    token=ARCH=="TOKEN_FIRST"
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
        if v[1]>=.85:
            for mode in MODES:
                p=model if mode=="fixed" else learn(w,tr,mode,True)
                row["comparisons"][mode]={"id":objective(p,te,mode),"ood":objective(p,oo,mode),"coefficients":p[3].tolist()}
        rows.append(row)
    print(json.dumps({"arch":ARCH,"updates":STEPS,"metrics":["cross_entropy","accuracy"],"rows":rows},separators=(',',':')))
main()
