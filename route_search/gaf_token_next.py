#!/usr/bin/env python3
"""Paired experiments: backward token shaping vs forward diagonal attention bias.
No residual additions in candidates; bias changes attention weights, not identity bypass.
The 50-update n3 route screen is not a filter for these fixed longer comparisons.
"""
from __future__ import annotations
import argparse, json, hashlib, itertools, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import gaf_pilot as old
from route_model import RouteModel
from train_routes import Config, sampler, make_eval, evaluate, hardware

MODES=('identity','token_restore16','contrast4','query8','diag3_identity','diag3_token_restore16')
def mode_base(mode): return mode.removeprefix('diag3_')
def token_rms(g): return g.square().mean(-1,keepdim=True).sqrt()
def transform(g,mode,outgoing=None):
    mode=mode_base(mode)
    tiny=torch.finfo(g.dtype).tiny
    if mode=='identity': return g
    if mode=='token_restore16':
        if outgoing is None: raise ValueError('outgoing token RMS required')
        return g*(outgoing/token_rms(g).clamp_min(tiny)).clamp(.25,16)
    if mode=='query8':
        h=g.clone(); h[:,-1,:]*=8
        return h
    if mode=='contrast4':
        mean=g.mean(-2,keepdim=True)
        u=mean+4*(g-mean)
        return u*(old.rms(g)/old.rms(u).clamp_min(tiny))
    raise ValueError(mode)

class ExtendedModel(old.GAFModel):
    def __init__(self,c,stages,mode,residual=False):
        super().__init__(c,stages,mode,residual)
        self.diag_bias=3.0 if mode.startswith('diag3_') else 0.0
        if self.diag_bias:
            if residual: raise ValueError('diagonal-bias residual controls not planned')
            self.mask=torch.zeros_like(self.mask,dtype=torch.float32).masked_fill(~self.mask,-torch.inf)+self.diag_bias*torch.eye(self.mask.shape[0])
    def forward_from_state(self,x,stages_override=None,trace=False):
        if stages_override is not None or trace: raise ValueError('fixed route')
        for stage in self._stage_indices:
            outs=[]
            for branch in stage:
                z=x
                for idx in branch:
                    v=z.view_as(z)
                    out=self.blocks[idx](v,self.mask)
                    mode=mode_base(self.mode)
                    if torch.is_grad_enabled() and v.requires_grad and mode!='identity':
                        cache={}
                        if mode=='token_restore16':
                            def capture(g,c=cache): c['r']=token_rms(g); return g
                            out.register_hook(capture)
                        def hook(g,c=cache,m=mode): return transform(g,m,c.get('r'))
                        v.register_hook(hook)
                    z=out
                outs.append(z)
            x=outs[0] if len(outs)==1 else torch.stack(outs).mean(0)
        return x

@torch.no_grad()
def sensitivity(model,b):
    # Intervention on question only, same graph and hop. Do not use changed labels here.
    other=dict(b);other['start']=(b['start']+1)%model.config.nodes
    x=model.encode(b); y=model.encode(other); rows=[]
    def stats(a,z):
        return dict(query_delta=float((a[:,-1]-z[:,-1]).norm()),
                    token_centered_fraction=float((a-a.mean(-2,keepdim=True)).norm()/a.norm().clamp_min(1e-30)))
    rows.append({'stage':0,**stats(x,y)})
    for i,stage in enumerate(model._stage_indices,1):
        xx=[]; yy=[]
        for branch in stage:
            a=x; z=y
            for j in branch:
                a=model.blocks[j](a,model.mask);z=model.blocks[j](z,model.mask)
            xx.append(a);yy.append(z)
        x=xx[0] if len(xx)==1 else torch.stack(xx).mean(0)
        y=yy[0] if len(yy)==1 else torch.stack(yy).mean(0)
        rows.append({'stage':i,**stats(x,y)})
    rows[-1]['prediction_changes']=int((model.readout(x).argmax(-1)!=model.readout(y).argmax(-1)).sum())
    return rows

def audit():
    old.init_worker(); torch.manual_seed(20)
    c=Config(dim=32,layers=3,task='memory'); shape=[['A','BCABC']]
    ref=RouteModel(c,shape); b=sampler('memory')(np.random.default_rng(78),8,c)
    checked={}
    base=ExtendedModel(c,shape,'identity');base.load_state_dict(ref.state_dict())
    diag=ExtendedModel(c,shape,'diag3_identity');diag.load_state_dict(ref.state_dict())
    a=ref(b);z=base(b);assert torch.equal(a,z)
    F.cross_entropy(a,b['target']).backward();F.cross_entropy(z,b['target']).backward()
    assert all(torch.equal(p.grad,q.grad) for p,q in zip(ref.parameters(),base.parameters()))
    for mode in MODES:
        m=ExtendedModel(c,shape,mode);m.load_state_dict(ref.state_dict());r=diag if mode.startswith('diag3_') else base
        assert torch.equal(m(b),r(b));d,g=old.diagnostic(m,b);assert torch.isfinite(g).all()
        zero=torch.zeros(2,17,32);assert torch.equal(transform(zero,mode,torch.ones(2,17,1)),zero)
        checked[mode]={'same_forward_within_bias':True,'finite':True,'zero_preserved':True,**d}
    assert not torch.equal(diag(b),base(b))
    return {'identity_grad_bitwise':True,'bias_changes_forward':True,'checks':checked}

def jobs(out,steps,seed):
    routes=[r for r in map(json.loads,(Path(__file__).parent/'residual_free_routes_19714.jsonl').open()) if r['physical_blocks'] in (2,3)]
    alljobs=[]
    def add(shape,physical,task,mode,residual=False):
        r=next(x for x in routes if x['physical_blocks']==physical and x['stages']==shape)
        rid='CTRL-residual-'+r['id'] if residual else r['id']
        alljobs.append(dict(id=f"{rid}_{mode}_{task}_s{seed}",route_id=rid,stages=shape,physical_blocks=physical,mode=mode,task=task,seed=seed,dim=64,batch=32,steps=steps,warmup=100,residual=residual,output=str(out),min_depth=r['min_serial_depth'],max_depth=r['max_serial_depth'],revisit=r['has_path_revisit']))
    # Same 2x2 forward/backward factorial for deep routes, plus two more backward-only methods.
    for p,s in [(2,[['ABAB']]),(3,[['ABCABC']])]:
        for mode in MODES: add(s,p,'memory',mode)
        for mode in ('identity','token_restore16','diag3_identity','diag3_token_restore16'): add(s,p,'addition',mode)
    # Fixed topology comparisons; 6 visits and 3 physical blocks throughout.
    for shape in ([['A','BCABC']],[['AB','BCAC']],[['AB','BC','CA']]):
        add(shape,3,'memory','identity');add(shape,3,'addition','identity')
    for task in ('memory','addition'):add([['ABCABC']],3,task,'identity',True)
    return alljobs

def evaluate_all(out):
    old.init_worker(); jj=json.loads((out/'jobs.json').read_text()); results=[]
    assert all((out/(j['id']+'.json')).exists() for j in jj)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    lock={'policy':'All fixed completed comparisons; no validation filtering; all planned jobs recorded before any test.', 'test_seed':2026120711,'id_n':2048,'ood_n':1536,'jobs_sha256':sha(out/'jobs.json'),'result_sha256':{},'weights_sha256':{}}
    for j in jj:
        k=j['id'];p=out/(k+'.json');r=json.loads(p.read_text());assert r['job']==j
        lock['result_sha256'][k]=sha(p)
        if r['failure'] is None and r['updates']==j['steps']:lock['weights_sha256'][k]=sha(out/(k+'.pt'))
    lp=out/'test_lock.json'; lt=json.dumps(lock,indent=2,sort_keys=True)+'\n'
    if lp.exists():assert lp.read_text()==lt
    else:lp.write_text(lt)
    pred=out/'test_predictions';pred.mkdir(exist_ok=True)
    for j in jj:
        k=j['id'];r=json.loads((out/(k+'.json')).read_text());c=old.config(j)
        if k not in lock['weights_sha256']:results.append({'job':j,'failure':r['failure']});continue
        model=ExtendedModel(c,j['stages'],j['mode'],j['residual']);torch.manual_seed(c.seed);model.reset(c.init) # reset below via fresh constructor for exact original init
        torch.manual_seed(c.seed);model=ExtendedModel(c,j['stages'],j['mode'],j['residual']);assert old.params_hash(model)==r['initial_hash']
        b=sampler(c.task)(np.random.default_rng(700000+c.seed),c.batch,c)
        initial_sensitivity=sensitivity(model,b) if c.task=='memory' else None
        model.load_state_dict(torch.load(out/(k+'.pt'),weights_only=True));m,arr=evaluate(model,make_eval(c,lock['test_seed'],lock['id_n']),save_arrays=True);ood=None
        if c.task=='addition':ood,aa=evaluate(model,make_eval(c,lock['test_seed'],lock['ood_n'],counts=[5,6,7]),save_arrays=True);arr.update({'ood_'+n:v for n,v in aa.items()})
        np.savez_compressed(pred/(k+'.npz'),**arr)
        final_sensitivity=sensitivity(model,b) if c.task=='memory' else None
        d,g=old.diagnostic(model,b);model.mode='identity';true,g0=old.diagnostic(model,b);d['param_grad_cos_to_exact']=float(F.cosine_similarity(g,g0,dim=0));d['true_query_grad_norm']=true['query_grad_norm'];d['true_input_grad_norm']=true['input_grad_norm']
        results.append({'job':j,'train':r['train'],'validation':r['validation'],'test':m,'ood':ood,'initial_diagnostic':r['initial_diagnostic'],'final_diagnostic':d,'initial_sensitivity':initial_sensitivity,'final_sensitivity':final_sensitivity})
    (out/'test_results.json').write_text(json.dumps(results,indent=2,allow_nan=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--steps',type=int,default=1500);p.add_argument('--seed',type=int,default=6111);p.add_argument('--eval',action='store_true');p.add_argument('--audit-only',action='store_true');a=p.parse_args();o=a.output;o.mkdir(parents=True,exist_ok=True)
    if a.eval:evaluate_all(o);return
    (o/'audit.json').write_text(json.dumps(audit(),indent=2));print('AUDIT PASS',flush=True)
    if a.audit_only:return
    j=jobs(o,a.steps,a.seed);(o/'jobs.json').write_text(json.dumps(j,indent=2));(o/'hardware.json').write_text(json.dumps(hardware(),indent=2));old.GAFModel=ExtendedModel;old.run(j,a.workers)
if __name__=='__main__':main()
