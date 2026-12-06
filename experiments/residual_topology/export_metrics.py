"""Create compact public count/log exports from full raw JSON records."""
import csv, glob, json, itertools, hashlib, statistics, collections
from pathlib import Path
DIRS=('pilot150','baseline1500','topology1500','joint1500')
rows=[json.loads(p.read_text()) for d in DIRS for p in sorted(Path(d).glob('*.json')) if p.name not in ('audit.json','protocol.json')]
g=collections.defaultdict(list)
for r in rows: g[r['steps'],r['task'],r['top'],r['resid'],r['mode']].append(r)
assert len(rows)==168 and len(g)==56 and sum(r['steps'] for r in rows)==138600
assert all(len(v)==3 and sorted(x['seed'] for x in v)==[6130,6131,6132] for v in g.values())
for name,header,func in [
 ('panel_counts.tsv','steps\ttask\ttop\tlocal\tmode\tval_correct\tood_correct\tval_loss\tood_loss\tseconds\tclips',lambda v:[','.join(str(r['val'][0]) for r in v),','.join(str(r['ood_val'][0]) if r['ood_val'] else '-' for r in v),','.join(format(r['val'][2],'.6g') for r in v),','.join(format(r['ood_val'][2],'.6g') if r['ood_val'] else '-' for r in v),','.join(format(r['seconds'],'.6g') for r in v),','.join(str(r['clips']) for r in v)]),
 ('panel_curves.tsv','steps\ttask\ttop\tlocal\tmode\ttrain_loss_correct_gradnorm_by_checkpoint_seed6130\tseed6131\tseed6132',lambda v:[';'.join(','.join([str(c[0]),format(c[1],'.6g'),str(c[2]),format(c[3],'.6g')]) for c in r['curve']) for r in v]),
 ('panel_diagnostics.tsv','steps\ttask\ttop\tlocal\tmode\tinitial_query_norm\tfinal_query_norm\tinitial_param_cos\tfinal_param_cos\tinitial_virtual_delta\tfinal_virtual_delta',lambda v:[','.join(format(r[k][f],'.6g') for r in v) for f in ('query_norm','param_cos','virtual_sgd_delta') for k in ('diagnostic','final_diagnostic')])]:
    with open(name,'w') as f:
        f.write(header+'\n')
        for k,v in sorted(g.items()): f.write('\t'.join(map(str,k))+'\t'+'\t'.join(func(sorted(v,key=lambda r:r['seed'])))+'\n')
print('exported',len(rows),len(g))
