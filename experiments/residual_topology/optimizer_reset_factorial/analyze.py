"""Verify every logical cell, then evaluate only the prespecified 20 confirmation models."""
import csv, hashlib, itertools, json, math, statistics as st
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from scipy.stats import t, binomtest
import factorial as f,pilot

def pct(x):return 100*x[0]/x[1]
def paired(vals,alpha=.05):
    x=np.asarray(vals,dtype=float);n=len(x);mean=float(x.mean());half=float(t.ppf(1-alpha/2,n-1)*x.std(ddof=1)/math.sqrt(n));perms=np.asarray(list(itertools.product((-1.,1.),repeat=n)))
    p=float(np.mean(np.abs(perms@x/n)>=abs(mean)-1e-12))
    return dict(mean=mean,ci=[mean-half,mean+half],alpha=alpha,per_seed=x.tolist(),wins=int(sum(x>0)),ties=int(sum(x==0)),losses=int(sum(x<0)),sign_flip_p=p)
def key(task,local,seed,mask):return f'{task}_{local}_{seed}_{mask}'
def load():
    lock=json.loads(Path('protocol.json').read_text());assert all(f.sha(p)==s for p,s in lock['source_hashes'].items());rows=[];panels=[];n_recomputed=0;identical=0;split={}
    for task,local,seed,masks in lock['jobs']:
        panel=json.loads(Path('runs',f'panel_{task}_{local}_{seed}.json').read_text());panels.append(panel)
        group=[];rng=np.random.default_rng(700000+seed);h=hashlib.sha256()
        for _ in range(f.STEPS):h.update(bytes.fromhex(pilot.digest(pilot.sample(rng,pilot.BATCH,task))))
        for mask in masks:
            p=Path('runs',key(task,local,seed,mask)+'.json');r=json.loads(p.read_text());assert (r['task'],r['local'],r['seed'],r['mask'])==(task,local,seed,mask)
            assert r['steps']==f.STEPS and r['failure'] is None and r['params']==51424 and r['stream']==h.hexdigest();assert f.sha(p.with_suffix('.pt'))==r['weight_sha256'];r['weight_path']=str(p.with_suffix('.pt'))
            torch.manual_seed(seed);m=pilot.Model('A',local,'native');assert pilot.digest(m.parameters())==r['initial'];m.load_state_dict(torch.load(r['weight_path'],weights_only=True));r['param_digest']=pilot.digest(m.parameters());group.append(r)
            assert pilot.evaluate(m,pilot.sample(np.random.default_rng(f.VAL),512,task))==r['curve'][-1]['val'];n_recomputed+=1
            if task=='addition':assert pilot.evaluate(m,pilot.sample(np.random.default_rng(f.OOD_VAL),512,task,True))==r['curve'][-1]['ood'];n_recomputed+=1
            for e in r['events']:
                for b,k in zip(mask,('m_norm','v_norm','step')):assert e['after'][k]==([0] if k=='step' else 0.) if b=='1' else e['before'][k]==e['after'][k]
        assert len({(r['initial'],r['stream'],r['params']) for r in group})==1
        if panel['first_trigger'] is None:assert len({r['param_digest'] for r in group})==1;identical+=len(group)
        assert panel['physical_updates']==panel['prefix_steps']+sum(r['steps']-panel['prefix_steps'] for r in group);rows+=group
    assert len(rows)==110
    return lock,rows,panels,n_recomputed,identical

def fingerprints(b):
    a=np.concatenate([x.numpy().reshape(len(b[-1]),-1).view(np.uint8).reshape(len(b[-1]),-1) for x in b[:-1]],axis=1)
    return {hashlib.sha256(x.tobytes()).digest() for x in a}
def split_check(sets):
    fs={k:fingerprints(v) for k,v in sets.items()};over={k:0 for k in fs};pairs={a+':'+b:len(fs[a]&fs[b]) for a,b in itertools.combinations(fs,2)}
    for s in f.SEEDS:
        rng=np.random.default_rng(700000+s)
        for _ in range(f.STEPS):
            x=fingerprints(pilot.sample(rng,pilot.BATCH,'addition'))
            for k,v in fs.items():over[k]+=len(x&v)
    return dict(eval_pair_overlap=pairs,train_overlap=over)
def evaluate(m,b):
    with torch.no_grad():z=torch.cat([m(tuple(v[i:i+64] for v in b)) for i in range(0,len(b[-1]),64)])
    pred=z.argmax(-1).numpy();return [int((pred==b[-1].numpy()).sum()),len(pred),float(F.cross_entropy(z,b[-1]))],pred

def main():
    pilot.worker();lock,rows,panels,nr,identical=load();lookup={(r['task'],r['local'],r['seed'],r['mask']):r for r in rows};out=Path('summary');out.mkdir(exist_ok=False)
    confirm=[lookup['addition',0,s,m] for s,m in itertools.product(f.SEEDS,('000','111'))]
    (out/'evaluation_lock.json').write_text(json.dumps(dict(protocol_sha256=f.sha('protocol.json'),weights={r['weight_path']:r['weight_sha256'] for r in confirm},primary=lock['primary'],analysis_source_sha256=f.sha(__file__)),indent=2)+'\n')
    sets={'monitor':pilot.sample(np.random.default_rng(f.MON),128,'addition'),'val':pilot.sample(np.random.default_rng(f.VAL),512,'addition'),'ood_val':pilot.sample(np.random.default_rng(f.OOD_VAL),512,'addition',True),'test':pilot.sample(np.random.default_rng(f.TEST),2048,'addition'),'ood_test':pilot.sample(np.random.default_rng(f.OOD_TEST),2048,'addition',True)}
    split=split_check(sets);print('split',split,flush=True);preds={k+'_target':sets[k][-1].numpy() for k in ('test','ood_test')}
    for r in confirm:
        m=pilot.Model('A',0,'native');m.load_state_dict(torch.load(r['weight_path'],weights_only=True))
        for k in ('test','ood_test'):
            r[k],p=evaluate(m,sets[k]);preds[f'{r["seed"]}_{r["mask"]}_{k}']=p;assert r[k][0]==int((p==preds[k+'_target']).sum())
    np.savez_compressed(out/'test_predictions.npz',**preds)
    stats=[];effects=[]
    for task,local in itertools.product(('memory','addition'),(0,1)):
        metric='val' if task=='memory' else 'ood'
        for mask in f.MASKS:
            g=[lookup[task,local,s,mask] for s in f.GRID];base=[lookup[task,local,s,'000'] for s in f.GRID];times=[r['seconds'] for r in g]
            stats.append(dict(task=task,local=local,mask=mask,seeds=f.GRID,id_correct=[r['curve'][-1]['val'][0] for r in g],ood_correct=[r['curve'][-1]['ood'][0] for r in g] if task=='addition' else None,id_mean=st.mean(pct(r['curve'][-1]['val']) for r in g),ood_mean=st.mean(pct(r['curve'][-1]['ood']) for r in g) if task=='addition' else None,events=[len(r['events']) for r in g],median_seconds=st.median(times),range_seconds=[min(times),max(times)],primary_delta=paired([pct(r['curve'][-1][metric])-pct(b['curve'][-1][metric]) for r,b in zip(g,base)])))
        # Average factorial effect across paired seed and other factor combinations; descriptive.
        for i,name in enumerate(('m','v','step')):
            ds=[]
            for s in f.GRID:
                plus=[pct(lookup[task,local,s,m]['curve'][-1][metric]) for m in f.MASKS if m[i]=='1'];minus=[pct(lookup[task,local,s,m]['curve'][-1][metric]) for m in f.MASKS if m[i]=='0'];ds.append(st.mean(plus)-st.mean(minus))
            effects.append(dict(task=task,local=local,factor=name,**paired(ds)))
    contrasts={k:paired([pct(lookup['addition',0,s,'111'][k])-pct(lookup['addition',0,s,'000'][k]) for s in f.SEEDS],.025) for k in ('test','ood_test')}
    decisions=dict(ood_pass=contrasts['ood_test']['mean']>2 and contrasts['ood_test']['ci'][0]>0,id_noninferior=contrasts['test']['ci'][0]>-2);decisions['pass']=all(decisions.values())
    primary=[]
    for mask in ('000','111'):
        g=[lookup['addition',0,s,mask] for s in f.SEEDS];primary.append(dict(mask=mask,seeds=f.SEEDS,id=[r['test'][0] for r in g],ood=[r['ood_test'][0] for r in g],id_mean=st.mean(pct(r['test']) for r in g),ood_mean=st.mean(pct(r['ood_test']) for r in g),triggered=sum(r['first_trigger'] is not None for r in g),events=[len(r['events']) for r in g],time_median=st.median(r['seconds'] for r in g),time_range=[min(r['seconds'] for r in g),max(r['seconds'] for r in g)]))
    audit=dict(logical_completed=len(rows),logical_updates=sum(r['steps'] for r in rows),physical_updates=sum(p['physical_updates'] for p in panels),panels=len(panels),no_trigger_panels=sum(p['first_trigger'] is None for p in panels),no_trigger_identical_cells=identical,checkpoint_hashes=len(rows),recomputed_streams=len(rows),recomputed_validation_metrics=nr,preflight_cases=len(json.loads(Path('preflight.json').read_text())),test_models=len(confirm),test_counts_recomputed=2*len(confirm),failures=0,split=split,test_hashes={k:pilot.digest(sets[k]) for k in ('test','ood_test')})
    result=dict(audit=audit,grid=stats,factor_effects=effects,primary=primary,contrasts=contrasts,decisions=decisions)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (out/'counts.tsv').open('w') as ff:
        ff.write('task\tlocal\tmask\tseeds\tid_val_correct_512\tood_val_correct_512\treset_events\n')
        for r in stats:ff.write('\t'.join([r['task'],str(r['local']),r['mask'],','.join(map(str,r['seeds'])),','.join(map(str,r['id_correct'])),','.join(map(str,r['ood_correct'])) if r['ood_correct'] else '-',','.join(map(str,r['events']))])+'\n')
    with (out/'primary.tsv').open('w') as ff:
        ff.write('mask\tseeds\tid_test_correct_2048\tood_test_correct_2048\treset_events\n')
        for r in primary:ff.write('\t'.join([r['mask'],','.join(map(str,r['seeds'])),','.join(map(str,r['id'])),','.join(map(str,r['ood'])),','.join(map(str,r['events']))])+'\n')
    with (out/'raw_runs.jsonl').open('w') as ff:
        for r in rows:ff.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(dict(audit=audit,primary=primary,contrasts=contrasts,decisions=decisions),indent=2),flush=True)
if __name__=='__main__':main()
