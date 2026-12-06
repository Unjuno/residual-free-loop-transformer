"""Verify, aggregate, and export all completed exploratory records, including reused A/B.
Run only after training stops; no Test. No selection by performance in runner.
"""
import argparse, csv, hashlib, itertools, json, math, statistics as st
from pathlib import Path
from single_edge import EDGES, SEEDS, TASKS

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checked(p):
    r=json.loads(p.read_text());assert r['failure'] is None and r['steps']==1500 and r['params']==51424
    assert r['weights_sha256']==sha(p.with_suffix('.pt'));return r

def panel(rows,keys):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return [(k,sorted(v,key=lambda r:r['seed'])) for k,v in sorted(groups.items())]
def pct(n):return n/512*100
def ci(vals):
    if len(vals)!=3:return None
    mean=st.mean(vals);half=4.302652729911275*st.stdev(vals)/math.sqrt(3);return [mean,mean-half,mean+half]

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);a=p.parse_args();prior=Path(a.prior);out=Path('summary');out.mkdir(exist_ok=False)
    single=[];factor=[];schedule=[]
    for d,top in [('baseline1500','A'),('topology1500','B')]:
        for f in sorted((prior/d).glob(f'*_{top}_*.json')):
            r=checked(f);r['reused']=True;r['edge']=[1,8] if top=='B' else None;r['path_attention']=1 if top=='B' else 4;single.append(r)
    for f in sorted(Path('single1500').glob('*_exact.json')):
        r=checked(f);r['reused']=False;edge=next(k for k,v in EDGES.items() if v==r['top']);r['edge']=list(edge);r['path_attention']=sum(i%2 for i in range(1,9) if i<=edge[0] or i>edge[1]);single.append(r)
    for r in single:
        if r['reused']:factor.append({**r,'factor':'neither' if r['top']=='A' else 'joint'})
    for f in sorted(Path('factor1500').glob('*_B_*.json')):
        r=checked(f);r['reused']=False;r['factor']=r['mode'];factor.append(r)
    for f in sorted(Path('schedule1500').glob('*_early.json'))+sorted(Path('schedule1500').glob('*_late.json')):
        r=checked(f);r['reused']=False;r['resid']=r['local'];schedule.append(r)
    allrows=[r for r in single if not r['reused']]+[r for r in factor if not r['reused']]+schedule
    for task,seed in itertools.product(TASKS,SEEDS):
        ref=[r for r in single if r['task']==task and r['seed']==seed]+[r for r in factor if r['task']==task and r['seed']==seed]+[r for r in schedule if r['task']==task and r['seed']==seed]
        assert len({(r['initial'],r['stream'],r['params']) for r in ref})==1
    # compact, exact counts and full precision diagnostics/curves retained in raw JSON records.
    for name,rows,keys in [('single_counts',single,['task','resid','top']),('factor_counts',factor,['task','resid','factor']),('schedule_counts',schedule,['task','schedule'])]:
        with (out/(name+'.tsv')).open('w') as f:
            f.write('\t'.join(keys+['seeds','val_correct','ood_correct'])+'\n')
            for k,g in panel(rows,keys):
                assert len({r['seed'] for r in g})==len(g)
                f.write('\t'.join([*map(str,k),','.join(str(r['seed']) for r in g),','.join(str(r['val'][0]) for r in g),','.join(str(r['ood_val'][0]) if r['ood_val'] else '-' for r in g)])+'\n')
    diag=[json.loads(p.read_text()) for p in sorted(Path('checkpoint_diagnostics').glob('*.json'))]; assert len({(r['task'],r['seed'],r['top'],r['local']) for r in diag})==len(diag)
    for r in diag:
        ref=next(q for q in single if (q['task'],q['seed'],q['top'],q['resid'])==(r['task'],r['seed'],r['top'],r['local']));assert ref['weights_sha256']==r['weight_hash']
    def metrics(rows,keys):
        return [dict(zip(keys,k),n=len(g),seeds=[r['seed'] for r in g],val=[pct(r['val'][0]) for r in g],ood=[pct(r['ood_val'][0]) for r in g if r['ood_val']],mean_val=st.mean(pct(r['val'][0]) for r in g),mean_ood=st.mean(pct(r['ood_val'][0]) for r in g) if g[0]['ood_val'] else None,success95=sum(pct(r['val'][0])>=95 for r in g),seconds_median=st.median(r['seconds'] for r in g)) for k,g in panel(rows,keys)]
    stats=dict(single=metrics(single,['task','resid','top']),factor=metrics(factor,['task','resid','factor']),schedule=metrics(schedule,['task','schedule']))
    mem=[r for r in single if r['task']=='memory' and not r['resid'] and r['top']!='A']
    stats['memory_attention_groups']=[dict(attention_count=k,n=len(g),success95=sum(pct(r['val'][0])>=95 for r in g),mean_val=st.mean(pct(r['val'][0]) for r in g)) for (k,),g in panel(mem,['path_attention'])]
    stats['factor_interactions']=[]
    for t,local in itertools.product(TASKS,(0,1)):
        g=[r for r in factor if r['task']==t and r['resid']==local]; by={(r['seed'],r['factor']):r for r in g};v=[]
        for s in SEEDS:
            key='val' if t=='memory' else 'ood_val';v.append(pct(sum(w*by[s,m][key][0] for m,w in [('joint',1),('neither',1),('forwardonly',-1),('backwardonly',-1)])))
        stats['factor_interactions'].append(dict(task=t,local=local,per_seed_pp=v,unadjusted_t95=ci(v)))
    (out/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    # Flat per-model CSV with exact count, loss, clipping, time, hashes and provenance.
    with (out/'all_runs.csv').open('w') as f:
        fields=['experiment','reused','task','seed','topology_or_schedule','local','mode','steps','params','val_correct','val_n','val_loss','ood_correct','ood_n','ood_loss','seconds','clips','initial_sha256','train_stream_sha256','weights_sha256']
        wr=csv.writer(f);wr.writerow(fields)
        for kind,rows in [('single',single),('factor',[r for r in factor if not r['reused']]),('schedule',schedule)]:
            for r in sorted(rows,key=lambda x:(x['task'],x['seed'],x['resid'],x.get('top',x.get('schedule')),x.get('mode','exact'))):wr.writerow([kind,r['reused'],r['task'],r['seed'],r.get('top',r.get('schedule')),r['resid'],r.get('mode','exact'),r['steps'],r['params'],*r['val'],*(r['ood_val'] or ['', '', '']),r['seconds'],r['clips'],r['initial'],r['stream'],r['weights_sha256']])
    # Publish local full raw records (no weights in JSON; separate checkpoint files).
    with (out/'raw_runs.jsonl').open('w') as f:
        for kind,rows in [('single',single),('factor',[r for r in factor if not r['reused']]),('schedule',schedule)]:
            for r in rows:f.write(json.dumps({'experiment':kind,**r},separators=(',',':'),allow_nan=False)+'\n')
    audit=dict(new_training_completed=len(allrows),new_updates=sum(r['steps'] for r in allrows),single_new=sum(not r['reused'] for r in single),single_planned=240,single_reused=sum(r['reused'] for r in single),single_total=len(single),factor_new=sum(not r['reused'] for r in factor),schedule_new=len(schedule),test_evaluated=0,nonfinite_failures=0,matched_initial_stream_parameters=True,verified_weight_hashes=len(allrows)+sum(r['reused'] for r in single),diagnosed_checkpoints=len(diag),highway_cases=576)
    audit['sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file()};(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit)
if __name__=='__main__':main()
