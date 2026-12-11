"""RFLT residual-rate follow-up: nonlinear re-evaluation of frozen proposals."""
import json
import numpy as np
N=6
D=4
I=np.eye(N)
L=.03
BASE=np.full(D,.65)

def evaluate(W,r,x,need_j=True):
    P=I.copy()
    layers=[]
    for w,t in zip(W,r):
        z=np.tanh(w@x)
        A=(1-z*z)[:,None]*w
        layers.append(A)
        if need_j:
            P=(I+t*A)@P
        x=x+t*z
    return x,P,layers

def frozen(A,r):
    P=I.copy()
    for a,t in zip(A,r):
        P=(I+t*a)@P
    return P

def obj(P,T,r):
    return float(np.mean(np.sum((P-T)**2,axis=(1,2)))+L*np.sum((r-BASE)**2))

def actual(W,points,T,r):
    ev=[evaluate(W,r,x) for x in points]
    return obj(np.array([e[1] for e in ev]),T,r),[e[2] for e in ev]

def proposal(A,T,r):
    cand=r.copy()
    for sweep in range(10):
        for i in range(D):
            cand[i]=0
            P=np.array([frozen(a,cand) for a in A])
            cand[i]=1
            B=np.array([frozen(a,cand) for a in A])-P
            cand[i]=np.clip((np.mean(np.sum(B*(T-P),axis=(1,2)))+L*BASE[i])/(np.mean(np.sum(B*B,axis=(1,2)))+L),0,1)
    return cand

def weights(kind,s):
    g=np.random.default_rng(s)
    W=[]
    for j in range(D):
        if kind=="dense":
            w=g.normal(0,1.7/np.sqrt(N),(N,N))
        elif kind=="cyclic_conv":
            k=g.normal(0,1.7/np.sqrt(3),3)
            w=sum(k[a]*np.roll(I,a-1,axis=0) for a in range(3))
        else:
            q=g.normal(size=(N,2))
            k=g.normal(size=(N,2))
            Z=q@k.T/np.sqrt(2.)
            E=np.exp(Z-Z.max(axis=1,keepdims=True))
            w=(E/E.sum(axis=1,keepdims=True))*g.choice([-1.9,1.9])
        W.append(w)
    points=g.normal(size=(5,N))
    T=np.array([I+.70*g.normal(size=(N,N))/np.sqrt(N) for x in points])
    return W,points,T

def case(k,s):
    W,X,T=weights(k,s)
    a0,F=actual(W,X[:3],T[:3],BASE)
    raw=proposal(F,T[:3],BASE)
    pred=obj(np.array([frozen(a,raw) for a in F]),T[:3],raw)
    raw_loss,_=actual(W,X[:3],T[:3],raw)
    hold0,_=actual(W,X[3:],T[3:],BASE)
    rr=BASE.copy()
    current=a0
    monotone_gap=0.
    accepted=0
    shortened=0
    for _ in range(6):
        _,F=actual(W,X[:3],T[:3],rr)
        target=proposal(F,T[:3],rr)
        for i in range(9):
            trial=rr+(target-rr)*(2.**-i)
            ll,_=actual(W,X[:3],T[:3],trial)
            if ll<current-1e-10:
                monotone_gap=max(monotone_gap,ll-current)
                rr,current=trial,ll
                accepted+=1
                shortened+=int(i>0)
                break
        else:
            break
    hold1,_=actual(W,X[3:],T[3:],rr)
    h=1e-5
    x=X[3]
    y,P,_=evaluate(W,rr,x)
    fd=np.column_stack([(evaluate(W,rr,x+h*u,False)[0]-evaluate(W,rr,x-h*u,False)[0])/(2*h) for u in I])
    assert pred<=a0+1e-10
    assert current<=a0+1e-10
    return a0,pred,raw_loss,current,hold0,hold1,accepted,shortened,float(np.max(np.abs(fd-P))),monotone_gap
out={}
for k in ("dense","cyclic_conv","fixed_qk_mixer"):
    z=np.array([case(k,s) for s in (2101,2102,2103,2104,2105,2106)])
    t=1e-9
    out[k]={"n":len(z),"mean":[float(x) for x in np.round(z[:,:6].mean(axis=0),8)],"surrogate_improves_but_actual_worsens":int(np.sum((z[:,1]<z[:,0]-t)&(z[:,2]>z[:,0]+t))),"refreshed_calibration_improves":int(np.sum(z[:,3]<z[:,0]-t)),"holdout_worsens":int(np.sum(z[:,5]>z[:,4]+t)),"accepted_steps":int(z[:,6].sum()),"shortened_steps":int(z[:,7].sum()),"max_fd_error":float(z[:,8].max()),"max_accepted_increase":float(z[:,9].max())}
print(json.dumps({"columns":["calibration_initial","frozen_predicted","nonlinear_raw","nonlinear_relinearized","holdout_initial","holdout_relinearized"],"families":out},sort_keys=True))
