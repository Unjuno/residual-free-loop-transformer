"""Exact-gradient, train-only query-information deep supervision.

No added forward shortcut. Auxiliary labels come from inputs, never Test labels.
The same auxiliary heads exist in every arm; lambda-zero arms never call them.
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import platform
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import pilot

STEPS, WORKERS = 1800, 4
TASKS = ('memory', 'addition')
SEEDS = {'discovery': tuple(range(2026121500, 2026121503)),
         'confirmation': tuple(range(2026121600, 2026121610))}
SPLITS = {'discovery': {'val':2026121512, 'ood_val':2026121513},
          'confirmation': {'val':2026121612, 'ood_val':2026121613,
                           'test':2026121614, 'ood_test':2026121615}}
METHODS = ('native','residual','aux003','aux010','aux100','shuffle003','shuffle010','shuffle100')
CANDIDATES = ('aux003','aux010','aux100')
LAMBDAS = {'native':0.,'residual':0.,'aux003':.03,'aux010':.1,'aux100':1.,
           'shuffle003':.03,'shuffle010':.1,'shuffle100':1.}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def sources():
    return {name:sha(name) for name in ('info.py','pilot.py')}


def check_lock():
    protocol=json.loads(Path('protocol.json').read_text())
    assert sources()==protocol['source_hashes'], 'Source changed after lock'
    return protocol


def environment():
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                cpu_model=next((s.strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown'),
                visible_cpus=os.cpu_count(),affinity=sorted(os.sched_getaffinity(0)),
                workers=WORKERS,threads_per_worker=1,clock='not fixed or measured',
                dtype='FP32',backend='PyTorch CPU SDPA',cuda_available=torch.cuda.is_available(),
                deterministic_algorithms=True,foreach=False,fused=False)


class Model(pilot.Model):
    def __init__(self,method,seed=0):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__('A',method=='residual','native')
        self.method=method
        # All arms have identical added random weights; main initialization is untouched.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(200000+seed)
            self.aux_heads=nn.ModuleList(nn.Linear(32,19,bias=False) for _ in range(8))
            for head in self.aux_heads:
                nn.init.xavier_uniform_(head.weight)

    def main_parameters(self):
        return (p for name,p in self.named_parameters() if not name.startswith('aux_heads.'))

    def states(self,batch,collect=False):
        src,dst,start,bits,_=batch
        x=torch.cat([self.src(src)+self.dst(dst)+self.role.weight[0],
                     (self.src(start)+self.hop(bits)+self.role.weight[1])[:,None]],1)
        queries=[]
        for op in self.ops:
            y=op(x,self.mask)
            x=x+y if self.method=='residual' else y
            if collect:
                queries.append(x[:,-1])
        return self.head(self.norm(x[:,-1])),queries

    def forward(self,batch):
        return self.states(batch,False)[0]

    def objective(self,batch,permutation=None):
        strength=LAMBDAS[self.method]
        logits,queries=self.states(batch,strength>0)
        task_loss=F.cross_entropy(logits,batch[-1])
        aux=logits.new_zeros(())
        if strength>0:
            start,bits=batch[2],batch[3]
            if self.method.startswith('shuffle'):
                if permutation is None:
                    raise ValueError('Shuffled controls require an independent batch permutation')
                start,bits=start[permutation],bits[permutation]
            losses=[]
            for head,query in zip(self.aux_heads,queries):
                decoded=head(F.layer_norm(query,(32,),eps=1e-5))
                losses.append(F.cross_entropy(decoded[:,:16],start)
                              +F.binary_cross_entropy_with_logits(decoded[:,16:],bits))
            aux=torch.stack(losses).mean()
        return task_loss+strength*aux,logits,task_loss,aux


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,
                             weight_decay=.01,foreach=False,fused=False)


def diagnostic(model,batch):
    model.zero_grad(set_to_none=True)
    z=model(batch)
    task=F.cross_entropy(z,batch[-1])
    task.backward()
    exact=torch.cat([p.grad.detach().flatten() for p in model.main_parameters()]).double()
    model.zero_grad(set_to_none=True)
    perm=torch.from_numpy(np.random.default_rng(2026121490).permutation(len(batch[-1])))
    total,zz,task_loss,aux=model.objective(batch,perm)
    total.backward()
    changed=torch.cat([p.grad.detach().flatten() for p in model.main_parameters()]).double()
    assert torch.equal(z,zz), 'Auxiliary loss changed main forward'
    cosine=float(torch.dot(exact,changed)/(exact.norm()*changed.norm()).clamp_min(1e-30))
    result=dict(param_cosine=cosine,param_norm_ratio=float(changed.norm()/exact.norm().clamp_min(1e-30)),
                task_loss=float(task_loss.detach()),auxiliary_loss=float(aux.detach()),
                total_loss=float(total.detach()),forward_bitwise_equal=True,
                gradient_interpretation='Exact derivative of task loss plus lambda times auxiliary loss')
    model.zero_grad(set_to_none=True)
    return result


def validation_sets(phase,task):
    s=SPLITS[phase]
    return {'val':pilot.sample(np.random.default_rng(s['val']),512,task),
            'ood_val':pilot.sample(np.random.default_rng(s['ood_val']),512,task,True) if task=='addition' else None}


def run(job):
    phase,task,seed,method=job
    name=f'{task}_{seed}_{method}'
    path=Path('runs')/phase/(name+'.json')
    if path.exists():
        raise FileExistsError(path)
    check_lock()
    torch.manual_seed(seed)
    model=Model(method,seed)
    initial=pilot.digest(model.parameters())
    initial_main=pilot.digest(model.main_parameters())
    opt=optimizer(model)
    rng=np.random.default_rng(700000+seed)
    aux_rng=np.random.default_rng(800000+seed)
    b0=pilot.sample(np.random.default_rng(700000+seed),pilot.BATCH,task)
    sets=validation_sets(phase,task)
    first=final=None
    curve,digests,aux_digests=[],[],[]
    done=attempted=clips=0
    seconds,failure=0.,None
    start=time.perf_counter()
    try:
        first=diagnostic(model,b0)
        for k in range(1,STEPS+1):
            tick=time.perf_counter()
            batch=pilot.sample(rng,pilot.BATCH,task)
            perm=torch.from_numpy(aux_rng.permutation(pilot.BATCH))
            digests.append(pilot.digest(batch))
            aux_digests.append(pilot.digest((perm,)))
            opt.param_groups[0]['lr']=.001*min(1.,k/30)
            opt.zero_grad(set_to_none=True)
            loss,z,main_loss,aux_loss=model.objective(batch,perm)
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(gn):
                raise FloatingPointError('Nonfinite loss or gradient norm')
            attempted+=1
            opt.step()
            done=k
            clips+=int(gn>1.)
            seconds+=time.perf_counter()-tick
            if k in (1,300,600,900,1200,1500,1800):
                curve.append(dict(step=k,train_loss=float(main_loss.detach()),aux_loss=float(aux_loss.detach()),
                                  total_loss=float(loss.detach()),gradient_norm=float(gn),
                                  **{key:pilot.evaluate(model,value) if value is not None else None for key,value in sets.items()}))
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite final parameters')
        final=diagnostic(model,b0)
    except Exception:
        failure=traceback.format_exc()
    weights=Path('weights')/phase/(name+'.pt')
    weights.parent.mkdir(parents=True,exist_ok=True)
    if weights.exists():
        raise FileExistsError(weights)
    torch.save(model.state_dict(),weights)
    digest=lambda items:hashlib.sha256(b''.join(bytes.fromhex(d) for d in items)).hexdigest()
    row=dict(phase=phase,task=task,seed=seed,method=method,steps=done,optimizer_step_calls=attempted,
             failure=failure,initial=initial,initial_main=initial_main,
             params=sum(p.numel() for p in model.parameters()),inference_params=sum(p.numel() for p in model.main_parameters()),
             parameters_receiving_training_gradients=56288 if LAMBDAS[method]>0 else 51424,
             lambda_aux=LAMBDAS[method],stream=digest(digests),batch_digests=digests,
             auxiliary_permutation_stream=digest(aux_digests),auxiliary_permutation_digests=aux_digests,
             validation_hashes={key:pilot.digest(value) if value is not None else None for key,value in sets.items()},
             curve=curve,clips=clips,training_seconds=seconds,wall_seconds=time.perf_counter()-start,
             initial_diagnostic=first,final_diagnostic=final,
             val=curve[-1]['val'] if curve else None,ood_val=curve[-1]['ood_val'] if curve else None,
             weight_path=str(weights),weight_sha256=sha(weights),param_digest=pilot.digest(model.parameters()),
             source_hashes=sources(),protocol_sha256=sha('protocol.json'))
    write_json(path,row)
    return {key:row[key] for key in ('task','seed','method','steps','failure','val','ood_val','training_seconds')}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('discovery','confirmation'))
    args=parser.parse_args()
    check_lock()
    methods=METHODS
    if args.phase=='confirmation':
        selection=json.loads(Path('selection.json').read_text())
        assert selection['source_hashes']==sources()
        assert selection['eligible'], 'No eligible information-preservation candidate'
        methods=('native','residual',selection['selected_method'],selection['selected_shuffle'])
    jobs=list(itertools.product((args.phase,),TASKS,SEEDS[args.phase],methods))
    np.random.default_rng(2026121507 if args.phase=='discovery' else 2026121607).shuffle(jobs)
    completion=Path(args.phase+'_completion.json')
    if completion.exists():
        raise FileExistsError(completion)
    write_json(args.phase+'_jobs.json',dict(jobs=jobs,source_hashes=sources(),protocol_sha256=sha('protocol.json'),
                                           environment=environment(),selection_sha256=sha('selection.json') if args.phase=='confirmation' else None))
    start=time.perf_counter()
    rows=[]
    with mp.get_context('fork').Pool(WORKERS,initializer=pilot.worker) as pool:
        for i,row in enumerate(pool.imap_unordered(run,jobs),1):
            rows.append(row)
            print(json.dumps(dict(index=i,total=len(jobs),**row)),flush=True)
    write_json(completion,dict(planned=len(jobs),completed=sum(r['steps']==STEPS and not r['failure'] for r in rows),
                               failed=sum(bool(r['failure']) for r in rows),wall_seconds=time.perf_counter()-start,
                               source_hashes=sources(),protocol_sha256=sha('protocol.json')))


if __name__=='__main__':
    main()
