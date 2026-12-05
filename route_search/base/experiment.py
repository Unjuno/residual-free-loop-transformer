#!/usr/bin/env python3
"""Controlled, small-scale residual-placement experiments. No external data.

All architectures share parameters shapes, initial draws, data order, optimiser,
and train steps within a paired seed. Graph rows are complete (source,target)
tokens. A prefix mask lets graph rows see the graph and the last query see all
rows, without letting graph rows read the query. This is NOT an autoregressive LM.
"""
import argparse, copy, dataclasses, hashlib, json, math, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclasses.dataclass
class Config:
    variant: str = 'A'
    seed: int = 0
    stage: str = 'pilot'
    task: str = 'graph'
    nodes: int = 16
    dim: int = 64
    heads: int = 4
    layers: int = 2
    expansion: int = 4
    loops: int = 4
    steps: int = 3000
    batch: int = 32
    lr: float = 0.001
    weight_decay: float = 0.01
    clip: float = 1.0
    train_hops: int = 4
    warmup: int = 100
    init: str = 'standard'
    global_scale: float = 0.5
    injection: float = 0.0
    local_scale: float = 1.0
    mask: str = 'prefix'
    tied: bool = True
    eval_n: int = 1000
    eval_seed: int = 891723
    threads: int = 1


def sample(rng, size, c, hop=None):
    n = c.nodes
    order = rng.random((size, n)).argsort(1)
    p = np.empty_like(order)
    p[np.arange(size)[:, None], order] = np.roll(order, -1, axis=1)
    start = rng.integers(n, size=size)
    hops = rng.integers(1, c.train_hops + 1, size=size) if hop is None else np.full(size, hop)
    if c.task == 'memory':
        hops[:] = 1
    target = start.copy()
    for j in range(int(hops.max())):
        target = np.where(j < hops, p[np.arange(size), target], target)
    # Independent of the cycle order: do not leak traversal order through rows.
    src = rng.random((size, n)).argsort(1)
    dst = np.take_along_axis(p, src, axis=1)
    bits = ((hops[:, None] >> np.arange(3)) & 1).astype('float32')
    return {
        'src': torch.from_numpy(src).long(),
        'dst': torch.from_numpy(dst).long(),
        'start': torch.from_numpy(start).long(),
        'bits': torch.from_numpy(bits),
        'target': torch.from_numpy(target).long(),
        'hops': torch.from_numpy(hops).long(),
        'p': torch.from_numpy(p).long(),
    }


def slice_batch(b, sl):
    return {k: v[sl] for k, v in b.items()}


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.dh = c.dim // c.heads
        self.local = c.local_scale if c.variant in ('A', 'D') else 0.0
        self.ln1 = nn.LayerNorm(c.dim)
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        self.ln2 = nn.LayerNorm(c.dim)
        self.fc1 = nn.Linear(c.dim, c.expansion * c.dim, bias=False)
        self.fc2 = nn.Linear(c.expansion * c.dim, c.dim, bias=False)
        self.last_attention = None
        self.capture = False

    def forward(self, x, mask):
        z = self.ln1(x)
        b, t, d = z.shape
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4).unbind(0)
        if self.capture:
            attn = ((q @ k.transpose(-2, -1)) / math.sqrt(self.dh)).masked_fill(~mask, -torch.inf).softmax(-1)
            self.last_attention = attn.detach()
            z = attn @ v
        else:
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        z = self.proj(z.transpose(1, 2).reshape(b, t, d))
        x = self.local * x + z
        z = self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return self.local * x + z


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.src_emb = nn.Embedding(c.nodes, c.dim)
        self.dst_emb = nn.Embedding(c.nodes, c.dim)
        self.role = nn.Embedding(2, c.dim)
        self.hop = nn.Linear(3, c.dim, bias=False)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.final_norm = nn.LayerNorm(c.dim)
        self.head = nn.Linear(c.dim, c.nodes, bias=False)
        self.reset(c.init)
        if not c.tied:
            core = list(self.blocks)
            self.blocks = nn.ModuleList([copy.deepcopy(core[j % c.layers])
                                         for j in range(c.layers * c.loops)])
        t = c.nodes + 1
        mask = torch.ones(t, t, dtype=torch.bool)
        mask[:-1, -1] = False
        if c.mask == 'causal':
            mask = torch.ones(t, t, dtype=torch.bool).tril()
        elif c.mask == 'diagonal':
            mask = torch.eye(t, dtype=torch.bool)
            mask[-1, :] = True
        self.register_buffer('mask', mask, persistent=False)

    def reset(self, kind):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if kind == 'orthogonal':
                    nn.init.orthogonal_(m.weight)
                else:
                    nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.2)

    def encode(self, batch):
        edge = self.src_emb(batch['src']) + self.dst_emb(batch['dst']) + self.role.weight[0]
        query = self.src_emb(batch['start']) + self.hop(batch['bits']) + self.role.weight[1]
        return torch.cat((edge, query[:, None]), 1)

    def step(self, x, r=0, initial=None):
        old = x
        blocks = self.blocks if self.config.tied else self.blocks[r*self.config.layers:(r+1)*self.config.layers]
        for block in blocks:
            x = block(x, self.mask)
        if self.config.variant in ('C', 'D'):
            # Both terms get the same coefficient. 0.5 is the planned mean.
            x = self.config.global_scale * (old + x)
        if self.config.injection:
            x = x + self.config.injection * initial
        return x

    def readout(self, x):
        return self.head(self.final_norm(x[:, -1]))

    def forward(self, batch, loops=None, trace=False):
        loops = self.config.loops if loops is None else loops
        if not self.config.tied and loops != self.config.loops:
            raise ValueError('Untied model only supports its trained depth')
        x = self.encode(batch)
        initial = x
        states = [x] if trace else None
        for r in range(loops):
            x = self.step(x, r, initial)
            if trace:
                states.append(x)
        logits = self.readout(x)
        return (logits, states) if trace else logits


@torch.no_grad()
def evaluate(model, c, hops, repeats, size, seed):
    model.eval()
    results, arrays = [], {}
    for hop in hops:
        # Identical examples for every model, loop count, and training seed.
        b = sample(np.random.default_rng(seed + hop * 104729), size, c, hop)
        target = b['target'].numpy()
        arrays[f'target_h{hop}'] = target
        arrays[f'graph_h{hop}'] = b['p'].numpy()
        for r in repeats:
            pred, losses, margins = [], [], []
            for i in range(0, size, 128):
                bi = slice_batch(b, slice(i, i+128))
                out = model(bi, r)
                pred.append(out.argmax(-1).numpy())
                losses.extend(F.cross_entropy(out, bi['target'], reduction='none').tolist())
                margins.extend(out.softmax(-1).max(-1).values.tolist())
            p = np.concatenate(pred)
            arrays[f'pred_r{r}_h{hop}'] = p
            results.append({'hop': hop, 'loops': r, 'n': size,
                            'accuracy': float((p == target).mean()),
                            'loss': float(np.mean(losses)), 'confidence': float(np.mean(margins))})
    return results, arrays


@torch.no_grad()
def diagnostics(model, c):
    model.eval()
    batch = sample(np.random.default_rng(321456), 64, c, min(4, c.train_hops))
    loops = 12 if c.tied else c.loops
    for block in model.blocks:
        block.capture = True
    initial = model.encode(batch)
    x = initial
    records = []
    for r in range(loops + 1):
        tok = x[:, :-1]
        unit = F.normalize(tok, dim=-1)
        sim = unit @ unit.transpose(-1, -2)
        offdiag = (sim.sum((-1,-2)) - sim.diagonal(dim1=-2, dim2=-1).sum(-1)) / (c.nodes * (c.nodes - 1))
        centered = tok - tok.mean(1, keepdim=True)
        s = torch.linalg.svdvals(centered)
        prob = s / s.sum(-1, keepdim=True).clamp_min(1e-20)
        erank = (-(prob * prob.clamp_min(1e-20).log()).sum(-1)).exp()
        rec = {'loop': r, 'state_rms': x.square().mean().sqrt().item(),
               'query_rms': x[:, -1].square().mean().sqrt().item(),
               'token_cosine': offdiag.mean().item(),
               'centered_rms': centered.square().mean().sqrt().item(),
               'effective_rank_centered': erank.mean().item(),
               'readout_accuracy': (model.readout(x).argmax(-1) == batch['target']).float().mean().item()}
        if r:
            rec['relative_update'] = ((x - prev).norm() / prev.norm().clamp_min(1e-12)).item()
            rec['state_cosine_previous'] = F.cosine_similarity(x.flatten(1), prev.flatten(1)).mean().item()
            attn = model.blocks[-1 if c.tied else r*c.layers-1].last_attention
            entropy = -(attn * attn.clamp_min(1e-20).log()).sum(-1)
            rec['attention_entropy'] = entropy.mean().item()
        records.append(rec)
        if r < loops:
            prev = x
            x = model.step(x, r, initial)
    for block in model.blocks:
        block.capture = False
    return records


@torch.no_grad()
def interventions(model, c, n=512):
    """Perturbation robustness, NOT a semantic error-detector test.
    A donor query has the same graph and a different start. Original start is
    NOT re-injected in the main protocol; restoration need not be possible.
    """
    if not c.tied:
        return []
    b = sample(np.random.default_rng(639215), n, c, min(4, c.train_hops))
    donor = {k: v.clone() for k, v in b.items()}
    donor['start'] = b['p'].gather(1, b['start'][:, None]).squeeze(1)
    donor_target = b['p'].gather(1, b['target'][:, None]).squeeze(1)
    out = []
    for i in range(0, n, 64):
        bi, di = slice_batch(b, slice(i,i+64)), slice_batch(donor, slice(i,i+64))
        clean_logits, states = model(bi, trace=True)
        _, ds = model(di, trace=True)
        mid = c.loops // 2
        clean = clean_logits.argmax(-1)
        x = states[mid]
        gen = torch.Generator().manual_seed(7621+i)
        noise = torch.randn(x.shape, generator=gen) * x.square().mean().sqrt() * .1
        swapped = x.clone(); swapped[:, -1] = ds[mid][:, -1]
        zeroq = x.clone(); zeroq[:, -1] = 0
        cases = {'noise_10pct': x + noise, 'donor_query': swapped,
                 'zero_query': zeroq, 'restart': states[0].clone()}
        for name, z in cases.items():
            immediate = model.readout(z).argmax(-1)
            for r in range(mid, c.loops):
                z = model.step(z, r, states[0])
            pred = model.readout(z).argmax(-1)
            for j in range(len(pred)):
                out.append({'case': name, 'example': i+j, 'clean_correct': int(clean[j] == bi['target'][j]),
                            'immediate_correct': int(immediate[j] == bi['target'][j]),
                            'final_correct': int(pred[j] == bi['target'][j]),
                            'donor_consistent': int(pred[j] == donor_target[i+j])})
    return out


def run(c, outdir):
    torch.set_num_threads(c.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    model = Model(c)
    runid = f'{c.stage}_{c.task}_{c.variant}_s{c.seed}'
    path = Path(outdir) / runid
    path.mkdir(parents=True, exist_ok=False)
    (path/'config.json').write_text(json.dumps(dataclasses.asdict(c), indent=2))
    opt = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=c.weight_decay,
                           betas=(.9,.999), eps=1e-8)
    rng = np.random.default_rng(100000 + c.seed)
    val = sample(np.random.default_rng(72491), 256, c)
    logs = []
    start = time.perf_counter()
    train_seconds = 0.0
    diverged = False
    grad_norms = []
    for step in range(1, c.steps+1):
        model.train()
        lr = c.lr * min(1., step / max(1,c.warmup))
        for group in opt.param_groups:
            group['lr'] = lr
        b = sample(rng, c.batch, c)
        ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(b)
        loss = F.cross_entropy(logits, b['target'])
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), c.clip)
        if not torch.isfinite(grad):
            diverged = True
            break
        opt.step()
        train_seconds += time.perf_counter() - ts
        grad_norms.append(float(grad))
        if step == 1 or step % 250 == 0 or step == c.steps:
            model.eval()
            with torch.no_grad():
                vo = model(val)
                vl = F.cross_entropy(vo, val['target']).item()
                va = (vo.argmax(-1) == val['target']).float().mean().item()
            rec = {'step': step, 'train_loss': loss.item(), 'val_loss': vl, 'val_accuracy': va,
                   'grad_norm': float(grad), 'train_seconds': train_seconds,
                   'elapsed_seconds': time.perf_counter()-start}
            logs.append(rec)
            with (path/'training.jsonl').open('a') as f:
                f.write(json.dumps(rec)+'\n')
            print(json.dumps({'run': runid, **rec}), flush=True)
    torch.save({'config': dataclasses.asdict(c), 'state_dict': model.state_dict()}, path/'model.pt')
    test_hops = [1] if c.task == 'memory' else list(range(1,8))
    eval_loops = [1,2,4,8,12] if c.tied else [c.loops]
    ev, arrays = evaluate(model, c, test_hops, eval_loops, c.eval_n, c.eval_seed)
    np.savez_compressed(path/'predictions.npz', **arrays)
    diag = diagnostics(model, c)
    inter = interventions(model, c)
    result = {'config': dataclasses.asdict(c), 'parameters': sum(p.numel() for p in model.parameters()),
              'completed_steps': step if not diverged else step-1, 'diverged': diverged,
              'train_seconds': train_seconds, 'total_seconds': time.perf_counter()-start,
              'gradient_norm_median': float(np.median(grad_norms)),
              'gradient_clip_fraction': float(np.mean(np.array(grad_norms)>c.clip)),
              'evaluation': ev, 'diagnostics': diag, 'interventions': inter,
              'torch_version': torch.__version__, 'python': platform.python_version(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (path/'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'complete': runid, 'train_seconds': train_seconds,
                      'total_seconds': result['total_seconds']}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', help='JSON file containing Config values')
    parser.add_argument('--output', default=str(Path(__file__).parent/'results'))
    for field in dataclasses.fields(Config):
        if field.type is bool:
            parser.add_argument('--'+field.name.replace('_','-'), type=lambda x: x.lower()=='true')
        else:
            parser.add_argument('--'+field.name.replace('_','-'), type=field.type)
    args = vars(parser.parse_args())
    conf = args.pop('config')
    output = args.pop('output')
    values = json.loads(Path(conf).read_text()) if conf else {}
    values.update({k:v for k,v in args.items() if v is not None})
    run(Config(**values), output)


if __name__ == '__main__':
    main()
