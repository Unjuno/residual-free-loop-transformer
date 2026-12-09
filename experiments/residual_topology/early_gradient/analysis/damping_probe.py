"""Separate frozen prior-state diagnostic: one-pass polynomial weighting vs k4. No Test or training."""
import hashlib,io,json,math,statistics as st,zipfile
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
import early as e, pilot, adaptive as ad, train_feedback as tf
R=e.ROOT;ZIP=Path('/workspace/scratch/f4ef2671bd8f/adaptive_depth_20261209_full.zip')
SEEDS=(2026122500,2026122501,2026122502);STEPS=(0,300,900,1800);GAIN=(0.,.125,.25,.5,.75,.875,.95,1.,1.05,1.125,1.25,1.5,2.)
CAL=2026122690;HOLD=2026122691
class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):ctx.scale=scale;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return g*ctx.scale,None

def gradient(m,b,ps,scale):
    x=tf.embed(m,b)
    for op in m.ops:x=op(Gate.apply(x,scale),m.mask)+x
    z=m.head(m.norm(x[:,-1]));loss=F.cross_entropy(z,b[-1]);g=torch.autograd.grad(loss,ps)
    return z.detach(),tuple(a.detach() for a in g)
def error(x,y):
    d=ad.norm([a-b for a,b in zip(x,y)]);return d/max(ad.norm(y),1e-30)
def main():
    pilot.worker();p=R/'damping_protocol.json';assert not p.exists();e.dump(p,dict(prior_zip_sha256=e.sha(ZIP),seeds=SEEDS,steps=STEPS,gains=GAIN,cal=CAL,hold=HOLD,batch=16,source_sha=e.sha(__file__),policy='frozen previous BP states only; choose lowest relative gradient error vs k4 on calibration (tie smaller gain); compare on independent batch; no train/test or accuracy claims; exact endpoints compare k0 and BP'))
    rows=[]
    with zipfile.ZipFile(ZIP) as f,sdpa_kernel(SDPBackend.MATH):
        for seed in SEEDS:
            for step in STEPS:
                path=f'snapshots/addition_{seed}_{step}.pt';raw=f.read(path);m,_,ps,gr=tf.setup(seed);m.load_state_dict(torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu'));before=pilot.digest(ps);r=dict(seed=seed,step=step,checkpoint_sha256=hashlib.sha256(raw).hexdigest(),batches={})
                for key,bs in [('cal',CAL),('hold',HOLD)]:
                    b=pilot.sample(np.random.default_rng(np.random.SeedSequence([bs,seed,step])),16,'addition');z,_,bp,_=ad.gradient(m,b,ps,gr,'bp');_,_,k0,_=ad.gradient(m,b,ps,gr,'k0');_,_,k4,_=ad.gradient(m,b,ps,gr,'k4');es=[]
                    for g in GAIN:
                        zz,gg=gradient(m,b,ps,g);assert torch.equal(z,zz);err=error(gg,k4);bp_err=error(gg,bp);k0_err=error(gg,k0)
                        if g==0:assert k0_err<=2e-5
                        if g==1:assert bp_err<=2e-5
                        es.append(dict(gain=g,k4_relative_error=err,bp_relative_error=bp_err,k0_relative_error=k0_err))
                    r['batches'][key]=dict(batch_sha=pilot.digest(b),bp_to_k4=error(bp,k4),grid=es)
                g=min(r['batches']['cal']['grid'],key=lambda x:(x['k4_relative_error'],x['gain']))['gain'];r['selected_gain']=g;h=r['batches']['hold'];r['hold_error']=next(x['k4_relative_error'] for x in h['grid'] if x['gain']==g);r['hold_bp_error']=h['bp_to_k4'];assert before==pilot.digest(ps);rows.append(r)
    e.dump(R/'damping_probe.json',dict(rows=rows,states=len(rows),gradient_calls=len(rows)*2*(3+len(GAIN)),candidate_calls=len(rows)*2*len(GAIN),hold_better=sum(r['hold_error']<r['hold_bp_error']-1e-9 for r in rows),hold_tied=sum(abs(r['hold_error']-r['hold_bp_error'])<=1e-9 for r in rows),median_hold_error=st.median(r['hold_error'] for r in rows),median_hold_bp_error=st.median(r['hold_bp_error'] for r in rows),limitations='frozen local diagnostic only; fit to k4, not true gradient or OOD accuracy; no optimizer updates, no speed measurement; per-state gain selection incurs cost'))
    print([(r['seed'],r['step'],r['selected_gain'],r['hold_error'],r['hold_bp_error']) for r in rows])
if __name__=='__main__':main()
