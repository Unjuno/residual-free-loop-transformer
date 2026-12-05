#!/usr/bin/env python3
"""Frozen, resumable route discovery. Test sets are NOT read by this trainer."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, os, platform, signal, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'base'))
from experiment import Config, sample, slice_batch
from addition_run import sample_addition
from route_model import RouteModel

PROTOCOL = {
    'version': 'route-discovery-v1', 'client_date': '2026-12-05',
    'discovery_seed': 6100, 'tasks': ['memory', 'addition'],
    'steps': 3000, 'batch': 32, 'dim': 64, 'heads': 4, 'expansion': 4,
    'optimizer': 'AdamW', 'lr': 0.001, 'betas': [0.9, 0.999], 'eps': 1e-8,
    'weight_decay': 0.01, 'warmup': 100, 'gradient_clip_norm': 1.0,
    'dtype': 'float32', 'dropout': 0, 'threads_per_worker': 1,
    'train_rng_base': 700000, 'validation_seed': 2026120501,
    'validation_n': 2048, 'train_probe_first_batches': 32,
    'validation_log_every': 500, 'checkpoint_every': 500,
    'test_policy': 'No test generation during training; stage selection lock required.',
    'selection': ['validation_accuracy_desc', 'validation_loss_asc', 'max_serial_depth_asc', 'route_id_asc'],
    'early_stopping': 'No performance stopping. Nonfinite loss/grad is a numerical failure.',
    'merge': 'arithmetic_mean_of_transformed_outputs', 'residuals': False,
    'input_reinjection': False, 'auxiliary_loss': False, 'backward': 'full_standard_BPTT',
    'scope': 'stagewise serial-of-parallel-nonempty-serial-branches, each block exactly twice',
}

def json_save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_hashes():
    names = ['train_routes.py', 'route_model.py', 'base/experiment.py', 'base/addition_run.py']
    return {name: sha_file(ROOT / name) for name in names}

def params_hash(model):
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        h.update(name.encode()); h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def batch_digest(batch):
    h = hashlib.sha256()
    for name in ['src', 'dst', 'start', 'bits', 'target']:
        h.update(name.encode()); h.update(batch[name].numpy().tobytes())
    return h.digest()

def sampler(task):
    return sample_addition if task == 'addition' else sample

def config_for(job):
    return Config(variant='B', seed=job['seed'], stage=job['scope'], task=job['task'],
                  layers=job['physical_blocks'], loops=1, steps=PROTOCOL['steps'],
                  batch=PROTOCOL['batch'], dim=PROTOCOL['dim'], heads=PROTOCOL['heads'],
                  expansion=PROTOCOL['expansion'], lr=PROTOCOL['lr'],
                  weight_decay=PROTOCOL['weight_decay'], warmup=PROTOCOL['warmup'],
                  clip=PROTOCOL['gradient_clip_norm'], injection=0.0, tied=True)

def concat_batches(batches):
    return {key: torch.cat([b[key] for b in batches], 0) for key in batches[0]}

def make_eval(c, seed, n=2048, counts=None):
    """Stratified ID/OOD counts; examples common across all candidate seeds."""
    counts = counts or ([1, 2, 3, 4] if c.task == 'addition' else [1])
    assert n % len(counts) == 0
    return concat_batches([sampler(c.task)(np.random.default_rng(seed + k*104729), n//len(counts), c, hop=k)
                           for k in counts])

def small_balanced(batch, per_count=64):
    idx = torch.cat([torch.where(batch['hops'] == h)[0][:per_count] for h in batch['hops'].unique(sorted=True)])
    return slice_batch(batch, idx)

@torch.no_grad()
def evaluate(model, batch, batch_size=128, save_arrays=False):
    model.eval()
    predictions, losses = [], []
    for start in range(0, len(batch['target']), batch_size):
        b = slice_batch(batch, slice(start, start+batch_size))
        logits = model(b)
        predictions.append(logits.argmax(-1).cpu().numpy())
        losses.append(F.cross_entropy(logits, b['target'], reduction='none').cpu().numpy())
    pred, loss = np.concatenate(predictions), np.concatenate(losses)
    target, counts = batch['target'].numpy(), batch['hops'].numpy()
    by_count = {}
    for count in sorted(set(counts.tolist())):
        ix = counts == count
        by_count[str(count)] = {'n': int(ix.sum()), 'accuracy': float((pred[ix] == target[ix]).mean()), 'loss': float(loss[ix].mean())}
    metrics = {'n': len(target), 'correct': int((pred == target).sum()),
               'accuracy': float((pred == target).mean()), 'loss': float(loss.mean()), 'by_count': by_count}
    arrays = {'prediction': pred, 'target': target, 'loss': loss, 'count': counts}
    return (metrics, arrays) if save_arrays else metrics

def hardware():
    info = Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    model = next((x.split(':',1)[1].strip() for x in info.splitlines() if x.startswith('model name')), platform.processor())
    mhz = [float(x.split(':',1)[1]) for x in info.splitlines() if x.startswith('cpu MHz')]
    return {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
            'device': 'cpu', 'cpu_model': model, 'reported_clock_mhz_range': [min(mhz),max(mhz)] if mhz else None,
            'logical_cpus': os.cpu_count(), 'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(), 'batch': PROTOCOL['batch'],
            'dtype': 'float32', 'deterministic_algorithms': True,
            'backend': 'PyTorch CPU SDPA; no autocast; no quantization'}

def train(job, output_root, resume=True):
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.use_deterministic_algorithms(True)
    run = Path(output_root) / job['job_id']
    run.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    if (run/'result.json').exists():
        existing = json.loads((run/'result.json').read_text())
        if existing['job'] != job or existing['source_sha256'] != hashes:
            raise RuntimeError('Existing result is from different job/source; never silently reuse.')
        return existing
    c = config_for(job)
    rng = np.random.default_rng(PROTOCOL['train_rng_base'] + c.seed)
    torch.manual_seed(c.seed)
    model = RouteModel(c, job['stages'], residual=job.get('residual_control', False))
    initial_hash = params_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=c.weight_decay,
                                 betas=tuple(PROTOCOL['betas']), eps=PROTOCOL['eps'], foreach=False)
    # The first 1024 actual training examples, reconstructed with exactly the batch-size RNG calls.
    probe_rng = np.random.default_rng(PROTOCOL['train_rng_base'] + c.seed)
    probe = concat_batches([sampler(c.task)(probe_rng, c.batch, c)
                            for _ in range(PROTOCOL['train_probe_first_batches'])])
    val = make_eval(c, PROTOCOL['validation_seed'], PROTOCOL['validation_n'])
    probe_digest = batch_digest(probe).hex(); val_digest = batch_digest(val).hex()
    current_step, elapsed_before, chain = 0, 0., bytes(32)
    checkpoint_path = run/'checkpoint.pt'
    if resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if saved['job'] != job or saved['source_sha256'] != hashes:
            raise RuntimeError('Checkpoint source/job differs from frozen source.')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['numpy_rng_state']
        current_step = saved['step']; elapsed_before = saved['training_seconds']
        chain = bytes.fromhex(saved['training_stream_chain'])
        # Drop log records beyond the last durable optimizer checkpoint.
        if (run/'training.jsonl').exists():
            records = [json.loads(s) for s in (run/'training.jsonl').read_text().splitlines()]
            (run/'training.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records if r['step'] <= current_step))
    elif (run/'training.jsonl').exists():
        raise RuntimeError('Log without resumable checkpoint; explicit recovery required.')
    stop_requested = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop_requested.__setitem__(0, True))
    segment_start = time.perf_counter()
    def elapsed(): return elapsed_before + time.perf_counter()-segment_start
    def checkpoint(step):
        obj = {'job':job, 'protocol':PROTOCOL, 'config':dataclasses.asdict(c),
               'step':step, 'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
               'numpy_rng_state':rng.bit_generator.state, 'training_seconds':elapsed(),
               'training_stream_chain':chain.hex(), 'initial_parameter_sha256':initial_hash,
               'source_sha256':hashes}
        tmp = run/'checkpoint.tmp'; torch.save(obj,tmp); tmp.replace(checkpoint_path)
    json_save(run/'job.json', {'job':job, 'protocol':PROTOCOL, 'source_sha256':hashes, 'hardware':hardware()})
    numerical_failure = None
    last_loss, last_accuracy = None, None
    for step in range(current_step+1, c.steps+1):
        model.train()
        b = sampler(c.task)(rng, c.batch, c)
        chain = hashlib.sha256(chain + batch_digest(b)).digest()
        for group in optimizer.param_groups: group['lr'] = c.lr * min(1., step/c.warmup)
        optimizer.zero_grad(set_to_none=True)
        logits = model(b)
        loss = F.cross_entropy(logits, b['target'])
        if not bool(torch.isfinite(loss)):
            numerical_failure = {'step':step, 'reason':'nonfinite_loss'}; break
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip, error_if_nonfinite=False)
        if not bool(torch.isfinite(grad_norm)):
            numerical_failure = {'step':step, 'reason':'nonfinite_gradient'}; break
        optimizer.step()
        current_step = step
        last_loss = float(loss.detach()); last_accuracy = float((logits.argmax(-1)==b['target']).float().mean())
        if step==1 or step==100 or step%PROTOCOL['validation_log_every']==0 or step==c.steps:
            rec = {'step':step,'elapsed_seconds':elapsed(), 'online_preupdate_batch_accuracy':last_accuracy,
                   'online_preupdate_batch_loss':last_loss,'preclip_parameter_gradient_norm':float(grad_norm),
                   'learning_rate':optimizer.param_groups[0]['lr'],
                   'train_probe_postupdate':evaluate(model,small_balanced(probe)),
                   'validation_postupdate':evaluate(model,small_balanced(val))}
            with (run/'training.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
        if step % PROTOCOL['checkpoint_every']==0 or step==c.steps or stop_requested[0]:
            checkpoint(step)
        if stop_requested[0]:
            json_save(run/'interrupted.json', {'step':step,'resumable':True})
            return {'status':'interrupted','job':job,'step':step}
    if numerical_failure:
        checkpoint(current_step)
        result = {'status':'numerical_failure','job':job,'completed_updates':current_step,
                  'failure':numerical_failure,'source_sha256':hashes,'training_seconds':elapsed()}
        json_save(run/'result.json',result)
        return result
    training_seconds = elapsed()
    train_metrics, train_arrays = evaluate(model,probe,save_arrays=True)
    val_metrics, val_arrays = evaluate(model,val,save_arrays=True)
    np.savez_compressed(run/'discovery_predictions.npz',
                        **{'train_'+k:v for k,v in train_arrays.items()},
                        **{'validation_'+k:v for k,v in val_arrays.items()})
    result = {'status':'completed', 'job':job,'config':dataclasses.asdict(c),'protocol':PROTOCOL,
              'source_sha256':hashes, 'completed_updates':current_step,
              'train_examples_presented':current_step*c.batch, 'parameters':sum(p.numel() for p in model.parameters()),
              'initial_parameter_sha256':initial_hash,'final_parameter_sha256':params_hash(model),
              'training_stream_chain':chain.hex(),'training_probe_sha256':probe_digest,'validation_sha256':val_digest,
              'training_seconds':training_seconds,'hardware':hardware(),
              'train_probe_in_sample':train_metrics,'validation':val_metrics,
              'last_online_preupdate_batch':{'loss':last_loss,'accuracy':last_accuracy},
              'test':'NOT_GENERATED_NOT_EVALUATED',
              'block_call_budget':job['block_calls']*current_step*c.batch}
    json_save(run/'result.json',result)
    (run/'interrupted.json').unlink(missing_ok=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path,default=ROOT/'jobs.jsonl')
    p.add_argument('--job-id',required=True)
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    args=p.parse_args()
    job=next((json.loads(s) for s in args.jobs.read_text().splitlines() if json.loads(s)['job_id']==args.job_id),None)
    if job is None: raise ValueError('Unknown job ID')
    result=train(job,args.output)
    print(json.dumps({'job_id':args.job_id,'status':result['status'],
                      'updates':result.get('completed_updates',result.get('step')),
                      'validation':result.get('validation'),'seconds':result.get('training_seconds')}),flush=True)
if __name__=='__main__': main()
