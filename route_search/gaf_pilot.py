#!/usr/bin/env python3
"""Finite factorial pilot: backward-only transforms on each block input edge.
Original route_model and data samplers are unmodified. CPU FP32.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time, platform, itertools, multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from train_routes import Config, RouteModel, sampler, concat_batches, make_eval, evaluate, params_hash, batch_digest, hardware
ROOT=Path(__file__).resolve().parent
MODES=('identity','gain2','gain4','sqrt_rms','log_rms','restore16')

def rms(g):
    return g.square().mean(dim=(-2,-1),keepdim=True).sqrt()

def transform(g, mode, outgoing=None):
    if mode=='identity': return g
    if mode=='gain2': return 2*g
    if mode=='gain4': return 4*g
    r=rms(g)
    tiny=torch.finfo(g.dtype).tiny
    if mode=='restore16':
        # Restore input-adjoint RMS toward output-adjoint RMS, bounded gain.
        if outgoing is None: raise RuntimeError('missing outgoing adjoint')
        return g*(outgoing/r.clamp_min(tiny)).clamp(0.25,16)
    z=g/r.clamp_min(tiny)
    if mode=='sqrt_rms': u=z.sign()*z.abs().sqrt()
    elif mode=='log_rms': u=z.sign()*torch.log1p(z.abs())
    else: raise ValueError(mode)
    return u*(r/rms(u).clamp_min(tiny))

class GAFModel(RouteModel):
    def __init__(self,c,stages,mode,residual=False):
        super().__init__(c,stages,residual); self.mode=mode
    def forward_from_state(self,x,stages_override=None,trace=False):
        if stages_override is not None or trace: raise ValueError('pilot only uses fixed route')
        for stage in self._stage_indices:
            outs=[]
            for branch in stage:
                z=x
                for idx in branch:
                    # A distinct edge even for multiple branches from the same state.
                    v=z.view_as(z)
                    out=self.blocks[idx](v,self.mask)
                    if torch.is_grad_enabled() and v.requires_grad and self.mode!='identity':
                        cache={}
                        if self.mode=='restore16':
                            def capture(g,c=cache): c['r']=rms(g); return g
                            out.register_hook(capture)
                        def hook(g,c=cache,m=self.mode): return transform(g,m,c.get('r'))
                        v.register_hook(hook)
                    z=out
                outs.append(z)
            x=outs[0] if len(outs)==1 else torch.stack(outs).mean(0)
        return x

def init_worker():
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.use_deterministic_algorithms(True)

def config(job):
    return Config(variant='B',seed=job['seed'],task=job['task'],layers=job['physical_blocks'],loops=1,dim=job['dim'],heads=4,expansion=4,batch=job['batch'],steps=job['steps'],warmup=job['warmup'])

def diagnostic(m,b):
    x=m.encode(b); x.retain_grad(); m.zero_grad(set_to_none=True)
    loss=F.cross_entropy(m.readout(m.forward_from_state(x)),b['target']); loss.backward()
    g=x.grad.detach(); flat=torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None])
    return {'loss':float(loss.detach()),'input_grad_norm':float(g.norm()),'query_grad_norm':float(g[:,-1].norm()),'query_grad_fraction':float(g[:,-1].norm()/g.norm().clamp_min(1e-30)),'parameter_grad_norm':float(flat.norm())},flat

def audit():
    init_worker(); torch.manual_seed(1); c=Config(dim=32,layers=2,task='memory'); stages=[['A','BAB']]; b=sampler('memory')(np.random.default_rng(9),8,c)
    ref=RouteModel(c,stages); base=GAFModel(c,stages,'identity'); base.load_state_dict(ref.state_dict()); a=ref(b); z=base(b); assert torch.equal(a,z)
    F.cross_entropy(a,b['target']).backward(); F.cross_entropy(z,b['target']).backward()
    assert all(torch.equal(p.grad,q.grad) for p,q in zip(ref.parameters(),base.parameters()))
    _,g0=diagnostic(base,b); checks={}
    for mode in MODES:
        m=GAFModel(c,stages,mode); m.load_state_dict(ref.state_dict()); assert torch.equal(m(b),a)
        d,g=diagnostic(m,b); assert torch.isfinite(g).all(); assert torch.equal(transform(torch.zeros(2,17,32),mode,torch.ones(2,1,1)),torch.zeros(2,17,32)); checks[mode]={'same_forward':True,'zero_preserved':True,'param_grad_cos_to_exact':float(F.cosine_similarity(g,g0,dim=0)),**d}
    return {'identity_logits_and_parameter_grad_bitwise_equal':True,'checks':checks}

def train(job):
    path=Path(job['output'])/(job['id']+'.json'); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return json.loads(path.read_text())
    c=config(job); torch.manual_seed(c.seed); rng=np.random.default_rng(700000+c.seed)
    model=GAFModel(c,job['stages'],job['mode'],job['residual']); ih=params_hash(model)
    opt=torch.optim.AdamW(model.parameters(),lr=c.lr,weight_decay=c.weight_decay,foreach=False)
    sample=sampler(c.task); probe_rng=np.random.default_rng(700000+c.seed); probe=concat_batches([sample(probe_rng,c.batch,c) for _ in range(8)])
    val=make_eval(c,2026120501,512); b0=sampler(c.task)(np.random.default_rng(700000+c.seed),c.batch,c)
    d,g=diagnostic(model,b0); model.mode='identity'; _,g0=diagnostic(model,b0); model.mode=job['mode']; d['param_grad_cos_to_exact']=float(F.cosine_similarity(g,g0,dim=0)); del g,g0
    chain=bytes(32); curve=[]; t=time.perf_counter(); clip_count=0; updates=0; failure=None
    for step in range(1,c.steps+1):
        b=sample(rng,c.batch,c); chain=hashlib.sha256(chain+batch_digest(b)).digest()
        opt.param_groups[0]['lr']=c.lr*min(1,step/c.warmup); opt.zero_grad(set_to_none=True)
        logits=model(b); loss=F.cross_entropy(logits,b['target']); loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c.clip)
        if not torch.isfinite(loss) or not torch.isfinite(norm): failure='nonfinite'; break
        opt.step(); updates=step; clip_count+=int(float(norm)>c.clip)
        if step in (1,50,100,150,300,600,1000,1500,3000,c.steps): curve.append({'step':step,'loss':float(loss.detach()),'accuracy':float((logits.argmax(-1)==b['target']).float().mean()),'grad_norm_before_clip':float(norm)})
    secs=time.perf_counter()-t
    result={'job':job,'updates':updates,'failure':failure,'parameters':sum(p.numel() for p in model.parameters()),'initial_hash':ih,'train_stream_sha256':chain.hex(),'initial_diagnostic':d,'train_seconds':secs,'clip_fraction':clip_count/max(1,updates),'curve':curve}
    if failure is None:
        result['train']=evaluate(model,probe); result['validation']=evaluate(model,val)
        # Only validation during selection. Test is run separately on frozen winners.
        torch.save(model.state_dict(),path.with_suffix('.pt'))
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(result,allow_nan=False)); tmp.replace(path); return result

def jobs(output,steps,dim,batch,seeds,tasks,physical, modes,limit=None):
    routes=[r for r in map(json.loads,(ROOT/'residual_free_routes_19714.jsonl').open()) if r['physical_blocks']==physical]
    if limit: routes=routes[:limit]
    for r,mode,task,seed in itertools.product(routes,modes,tasks,seeds):
        yield dict(id=f"{r['id']}_{mode}_{task}_s{seed}",route_id=r['id'],stages=r['stages'],physical_blocks=physical,mode=mode,task=task,seed=seed,dim=dim,batch=batch,steps=steps,warmup=min(100,max(1,steps//10)),residual=False,output=str(output),min_depth=r['min_serial_depth'],max_depth=r['max_serial_depth'],revisit=r['has_path_revisit'])

def run(j,workers):
    with mp.get_context('fork').Pool(workers,initializer=init_worker) as pool:
        for i,r in enumerate(pool.imap_unordered(train,j,chunksize=1),1):
            if i%10==0 or i==len(j): print(f'{i}/{len(j)}',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='gaf/pilot');p.add_argument('--steps',type=int,default=150);p.add_argument('--dim',type=int,default=32);p.add_argument('--batch',type=int,default=16);p.add_argument('--workers',type=int,default=4);p.add_argument('--physical',type=int,default=2);p.add_argument('--seeds',nargs='+',type=int,default=[6101]);p.add_argument('--tasks',nargs='+',default=['memory','addition']);p.add_argument('--modes',nargs='+',default=list(MODES));p.add_argument('--audit-only',action='store_true');p.add_argument('--limit',type=int);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);(out/'audit.json').write_text(json.dumps(audit(),indent=2)); print('AUDIT PASS',flush=True)
    if a.audit_only:return
    j=list(jobs(out,a.steps,a.dim,a.batch,a.seeds,a.tasks,a.physical,a.modes,a.limit)); (out/'jobs.json').write_text(json.dumps(j,indent=2));(out/'hardware.json').write_text(json.dumps(hardware(),indent=2)); run(j,a.workers)
if __name__=='__main__':main()
