"""Post-primary descriptive OOD split. No training, re-selection or new gates."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import engine as e
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend


def main():
    e.pilot.worker();e.locked()
    summary=json.loads((e.ROOT/'summary.json').read_text())
    primary=json.loads((e.ROOT/'test_results.json').read_text())
    audit=json.loads((e.ROOT/'audit.json').read_text())
    assert audit['passed'] and audit['train_unique_value_multisets']==35
    names=list(summary['selection'].values())
    e.dump(e.ROOT/'semantic_slice_protocol.json',dict(posthoc=True,
        after_primary_summary_sha256=e.sha(e.ROOT/'summary.json'),
        source_sha256=e.sha(__file__),names=names,seeds=e.CONFIRM_SEEDS,
        rule='At most4 nonzero dst values is a value-multiset pattern in training support; >4 is outside training multiset support. Extra hops bits remain OOD in both. Threshold follows train generator, not fitted predictions. Fixed30models, same locked2048 OOD examples, descriptive counts only. No new learning, no candidate selection or adoption changes.'))
    batch=e.pilot.sample(np.random.default_rng(e.TEST_OOD),2048,'addition',True)
    assert e.pilot.digest(batch)==primary['batch_sha256']['test_ood']
    seen=(batch[1]!=0).sum(-1)<=4
    assert int(seen.sum())==audit['eval_multiset_train_seen_examples']['test_ood']
    rows=[];predictions=[]
    with sdpa_kernel(SDPBackend.MATH),torch.no_grad():
        for seed in e.CONFIRM_SEEDS:
            for name in names:
                path=e.ROOT/'confirm'/f'{seed}_{name}_1800.pt'
                state=torch.load(path,map_location='cpu',weights_only=True)
                m=e.SearchModel(seed,e.CONFIGS[name]);m.load_state_dict(state['model']);m.t=1800
                z=torch.cat([m(tuple(t[i:i+64] for t in batch)) for i in range(0,2048,64)])
                pred=z.argmax(-1);correct=pred==batch[-1]
                full=int(correct.sum());assert full==primary['models'][path.name]['test_ood'][0]
                rows.append(dict(seed=seed,name=name,full_correct=full,
                    seen_correct=int(correct[seen].sum()),seen_n=int(seen.sum()),
                    unseen_correct=int(correct[~seen].sum()),unseen_n=int((~seen).sum())))
                predictions.append(pred.numpy())
    out={}
    for name in names:
        rs=[r for r in rows if r['name']==name]
        out[name]={split:dict(mean=float(np.mean([100*r[split+'_correct']/r[split+'_n'] for r in rs])),
            values=[100*r[split+'_correct']/r[split+'_n'] for r in rs]) for split in ('seen','unseen')}
    np.savez_compressed(e.ROOT/'semantic_predictions.npz',predictions=np.stack(predictions),
        labels=batch[-1].numpy(),seen=seen.numpy())
    e.dump(e.ROOT/'semantic_slice.json',dict(protocol_sha256=e.sha(e.ROOT/'semantic_slice_protocol.json'),
        posthoc=True,rows=rows,summary=out,models_evaluated=30,optimizer_updates=0,
        predictions_sha256=e.sha(e.ROOT/'semantic_predictions.npz')))
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
