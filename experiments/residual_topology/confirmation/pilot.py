"""8-sublayer topology pilot; CPU FP32, validation only."""
import argparse, hashlib, itertools, json, multiprocessing as mp, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EDGES={'A':(), 'B':((1,8),), 'C':((1,3),(1,5),(1,8)), 'D':((1,8),(4,8),(6,8))}
SEEDS=(6130,6131,6132); TASKS=('memory','addition')
WIDTH=32; BATCH=16; ALPHA=0.5

def worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

class Fanout(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,k,mode):
        ctx.mode=mode; ctx.k=k
        return tuple(x.view_as(x) for _ in range(k))
    @staticmethod
    def backward(ctx,*gs):
        g=sum(gs)
        if ctx.mode=='mean': g=g/ctx.k
        if ctx.mode=='gain2': g=2*g
        return g,None,None

class Op(nn.Module):
    def __init__(self,attention):
        super().__init__(); self.attention=attention; self.norm=nn.LayerNorm(WIDTH)
        self.a=nn.Linear(WIDTH,3*WIDTH if attention else 4*WIDTH,bias=False)
        self.b=nn.Linear(WIDTH if attention else 4*WIDTH,WIDTH,bias=False)
    def forward(self,x,mask):
        z=self.a(self.norm(x))
        if not self.attention: return self.b(F.gelu(z))
        b,t,_=z.shape
        q,k,v=z.reshape(b,t,3,4,WIDTH//4).permute(2,0,3,1,4).unbind(0)
        return self.b(F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(b,t,WIDTH))

class Model(nn.Module):
    def __init__(self,top,resid,mode):
        super().__init__(); self.edges=EDGES[top]; self.resid=resid; self.mode=mode
        self.src=nn.Embedding(16,WIDTH); self.dst=nn.Embedding(16,WIDTH); self.role=nn.Embedding(2,WIDTH); self.hop=nn.Linear(3,WIDTH,bias=False)
        self.ops=nn.ModuleList(Op(i%2==0) for i in range(8)); self.norm=nn.LayerNorm(WIDTH); self.head=nn.Linear(WIDTH,16,bias=False)
        for m in self.modules():
            if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight)
            if isinstance(m,nn.Embedding): nn.init.normal_(m.weight,std=0.2)
        mask=torch.ones(17,17,dtype=torch.bool); mask[:-1,-1]=False; self.register_buffer('mask',mask)
    def forward(self,b,capture=False):
        src,dst,start,bits,_=b
        x=torch.cat([self.src(src)+self.dst(dst)+self.role.weight[0],(self.src(start)+self.hop(bits)+self.role.weight[1])[:,None]],1)
        self.saved_edges={}; self.input_state=x
        if capture: x.retain_grad()
        for i,op in enumerate(self.ops,1):
            y=op(x,self.mask)
            if self.resid: y=y+x
            for s,t in self.edges:
                if t==i: y=y+ALPHA*self.saved_edges[s,t]
            x=y
            outs=[(s,t) for s,t in self.edges if s==i]
            if outs:
                copies=tuple(x.view_as(x) for _ in outs) if self.mode=='native' else Fanout.apply(x,len(outs),self.mode)
                for edge,v in zip(outs,copies):
                    self.saved_edges[edge]=v
                    if capture: v.retain_grad()
        return self.head(self.norm(x[:,-1]))

def sample(rng,n,task,ood=False):
    order=rng.random((n,16)).argsort(1); p=np.empty_like(order); p[np.arange(n)[:,None],order]=np.roll(order,-1,axis=1)
    start=rng.integers(16,size=n); hops=np.ones(n,dtype=np.int64) if task=='memory' else rng.integers(5 if ood else 1,8 if ood else 5,size=n)
    src=rng.random((n,16)).argsort(1); dst=np.take_along_axis(p,src,1); target=p[np.arange(n),start]
    if task=='addition':
        active=rng.random((n,16)).argsort(1)<hops[:,None]; values=rng.integers(0,4,size=(n,16)); values[~active]=0
        dst=np.take_along_axis(values,src,1); target=values.sum(1)%4; start=np.zeros(n,dtype=np.int64)
    bits=((hops[:,None]>>np.arange(3))&1).astype('float32')
    return tuple(torch.from_numpy(v) for v in (src,dst,start,bits,target))

def digest(items):
    return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for v in items)).hexdigest()

def grad(m,b,mode):
    m.mode=mode; m.zero_grad(set_to_none=True); logits=m(b,True); loss=F.cross_entropy(logits,b[-1]); loss.backward()
    g=torch.cat([p.grad.flatten() for p in m.parameters()]); es=[v.grad.flatten() for v in m.saved_edges.values()]
    cos=lambda a,b:float(F.cosine_similarity(a,b,dim=0))
    return logits.detach(),g,{'query_norm':float(m.input_state.grad[:,-1].norm()),'edge_norms':[float(e.norm()) for e in es],'edge_cos':[cos(a,b) for a,b in itertools.combinations(es,2)],'loss':float(loss.detach())}

def diagnostic(m,b,mode):
    z,g,d=grad(m,b,'native'); zz,gg,_=grad(m,b,'exact'); assert torch.equal(z,zz)
    rel=float((g-gg).norm()/g.norm().clamp_min(1e-30)); assert rel<1e-6
    z2,g2,d2=grad(m,b,mode); assert torch.equal(z,z2)
    d2['exact_edge_norms']=d['edge_norms']; d2['exact_edge_cos']=d['edge_cos']; d2['exact_query_norm']=d['query_norm']; d2['identity_relative_error']=rel
    d2['param_cos']=float(F.cosine_similarity(g,g2,dim=0)); d2['param_norm_ratio']=float(g2.norm()/g.norm().clamp_min(1e-30))
    with torch.no_grad():
        old=[p.clone() for p in m.parameters()]; scale=0.001/g2.norm().clamp_min(1e-30)
        for p in m.parameters(): p.sub_(scale*p.grad)
        d2['virtual_sgd_delta']=float(F.cross_entropy(m(b),b[-1]))-d2['loss']
        for p,v in zip(m.parameters(),old): p.copy_(v)
    m.mode=mode; return d2

def evaluate(m,b):
    with torch.no_grad():
        z=torch.cat([m(tuple(t[i:i+64] for t in b)) for i in range(0,len(b[-1]),64)])
        return [int((z.argmax(-1)==b[-1]).sum()),len(b[-1]),float(F.cross_entropy(z,b[-1]))]

def run(job):
    task,seed,top,resid,mode,steps,out=job; path=Path(out)/f'{task}_{seed}_{top}_{resid}_{mode}.json'
    if path.exists(): raise FileExistsError(path)
    torch.manual_seed(seed); m=Model(top,resid,mode); ih=digest(m.parameters()); params=sum(p.numel() for p in m.parameters())
    rng=np.random.default_rng(700000+seed); val=sample(np.random.default_rng(2026120701),512,task)
    b0=sample(np.random.default_rng(700000+seed),BATCH,task); d=diagnostic(m,b0,mode)
    opt=torch.optim.AdamW(m.parameters(),lr=0.001,weight_decay=0.01,foreach=False); h=hashlib.sha256(); curve=[]; clips=0; t=time.perf_counter(); failure=None; completed=0
    for step in range(1,steps+1):
        b=sample(rng,BATCH,task); h.update(bytes.fromhex(digest(b))); opt.param_groups[0]['lr']=0.001*min(1,step/30)
        opt.zero_grad(set_to_none=True); z=m(b); loss=F.cross_entropy(z,b[-1]); loss.backward(); gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(gn): failure='nonfinite'; break
        opt.step(); completed=step; clips+=int(gn>1)
        if step in (1,50,100,150,300,600,1000,1500,steps): curve.append([step,float(loss.detach()),int((z.argmax(-1)==b[-1]).sum()),float(gn)])
    seconds=time.perf_counter()-t
    row=dict(task=task,seed=seed,top=top,resid=resid,mode=mode,steps=completed,failure=failure,params=params,initial=ih,stream=h.hexdigest(),seconds=seconds,clips=clips,curve=curve,diagnostic=d)
    if failure is None:
        row['val']=evaluate(m,val); row['ood_val']=evaluate(m,sample(np.random.default_rng(2026120702),512,task,True)) if task=='addition' else None
        row['final_diagnostic']=diagnostic(m,b0,mode)
        torch.save(m.state_dict(),path.with_suffix('.pt')); row['weights_sha256']=hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()
    path.write_text(json.dumps(row,allow_nan=False)); return row

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--steps',type=int,default=150); p.add_argument('--workers',type=int,default=4); p.add_argument('--joint',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    configs=[(t,r,'exact') for t,r in itertools.product(EDGES,(0,1))]
    if a.joint: configs += [(t,r,m) for t,r,m in itertools.product(('C','D'),(0,1),('gain2','mean')) if not(t=='D' and m=='mean')]
    jobs=[(task,seed,t,r,m,a.steps,str(out)) for task,seed,(t,r,m) in itertools.product(TASKS,SEEDS,configs)]
    meta=dict(jobs=jobs,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),cpu=os.cpu_count(),cpu_model=next((x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_limit=Path('/sys/fs/cgroup/memory.max').read_text().strip(),workers=a.workers,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),width=WIDTH,batch=BATCH,alpha=ALPHA,test='not generated')
    (out/'protocol.json').write_text(json.dumps(meta,indent=2)); start=time.perf_counter()
    with mp.get_context('fork').Pool(a.workers,initializer=worker) as pool:
        for i,row in enumerate(pool.imap_unordered(run,jobs),1): print(i,len(jobs),row['task'],row['seed'],row['top'],row['resid'],row['mode'],row.get('val'),flush=True)
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('*.json')) if p.name!='protocol.json']; groups={}
    for r in rows: groups.setdefault((r['task'],r['seed']),[]).append(r)
    audit=dict(planned=len(jobs),completed=sum(r['steps']==a.steps and r['failure'] is None for r in rows),wall_seconds=time.perf_counter()-start,matched=all(len({(r['initial'],r['stream'],r['params']) for r in g})==1 for g in groups.values()),test_evaluated=0)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)); print(audit,flush=True)
if __name__=='__main__': main()
