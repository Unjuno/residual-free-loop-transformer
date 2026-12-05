#!/usr/bin/env python3
"""Summarize and audit the n3 screen, token interventions, and retrained branches."""
import argparse, csv, hashlib, json, gzip, statistics, collections
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rank_corr(x,y):
    def rank(x):
        vals=np.asarray(x); order=np.argsort(vals,kind='stable'); out=np.empty(len(vals),float);i=0
        while i<len(vals):
            j=i+1
            while j<len(vals) and vals[order[j]]==vals[order[i]]:j+=1
            out[order[i:j]]=(i+j-1)/2;i=j
        return out
    return float(np.corrcoef(rank(x),rank(y))[0,1])
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];audit={};raw=[];stats={};
    for phase in ('n3_screen','token_long','branch_retrain'):
        root=a.root/phase
        if not (root/'jobs.json').exists():continue
        jobs=json.loads((root/'jobs.json').read_text()); testpath=root/'test_results.json';tests={r['job']['id']:r for r in json.loads(testpath.read_text())} if testpath.exists() else {};records=[];groups=collections.defaultdict(list);weight_count=0
        for j in jobs:
            f=root/(j['id']+'.json')
            if not f.exists():continue
            r=json.loads(f.read_text());assert r['job']==j
            if r['failure'] is None:assert r['updates']==j['steps'];assert (root/(j['id']+'.pt')).exists();weight_count+=1
            t=tests.get(j['id'],{});rec={'phase':phase,**{k:j[k] for k in ('id','route_id','physical_blocks','mode','task','seed','dim','batch','steps','min_depth','max_depth','revisit','residual')},'stages':json.dumps(j['stages'],separators=(',',':')),'updates':r['updates'],'failure':r['failure'],'parameters':r['parameters'],'initial_hash':r['initial_hash'],'train_stream_sha256':r['train_stream_sha256'],'train_seconds':r['train_seconds'],'clip_fraction':r['clip_fraction'],**{'init_'+k:v for k,v in r['initial_diagnostic'].items()}}
            for key,m in [('train',r.get('train')),('validation',r.get('validation')),('test',t.get('test')),('ood',t.get('ood'))]:
                if m:rec.update({key+'_acc':m['accuracy'],key+'_loss':m['loss'],key+'_n':m['n'],key+'_correct':m['correct']})
            if t.get('final_diagnostic'):rec.update({'final_'+k:v for k,v in t['final_diagnostic'].items()})
            if t.get('initial_sensitivity'):rec['initial_query_delta']=t['initial_sensitivity'][-1]['query_delta'];rec['final_query_delta']=t['final_sensitivity'][-1]['query_delta'];rec['initial_centered_fraction']=t['initial_sensitivity'][-1]['token_centered_fraction'];rec['final_centered_fraction']=t['final_sensitivity'][-1]['token_centered_fraction'];rec['final_prediction_changes']=t['final_sensitivity'][-1]['prediction_changes']
            if t.get('test'):
                z=np.load(root/'test_predictions'/(j['id']+'.npz'));assert int((z['prediction']==z['target']).sum())==t['test']['correct'];assert len(z['target'])==t['test']['n']
                if t.get('ood'):assert int((z['ood_prediction']==z['ood_target']).sum())==t['ood']['correct']
            groups[(j['physical_blocks'],j['task'],j['seed'],j['dim'],j['batch'],j['steps'])].append(r)
            raw.append({'phase':phase,'training':r,'test':t or None});records.append(rec);rows.append(rec)
        assert all(len({r['initial_hash'] for r in q})==1 and len({r['train_stream_sha256'] for r in q if r['failure'] is None})<=1 for q in groups.values())
        audit[phase]={'planned':len(jobs),'recorded':len(records),'completed':sum(r['updates']==r['steps'] and not r['failure'] for r in records),'updates':sum(r['updates'] for r in records),'weights_present':weight_count,'test_records':len(tests),'matched_initial_and_data_groups':len(groups),'jobs_sha256':sha(root/'jobs.json'),'train_seconds_median':statistics.median(r['train_seconds'] for r in records),'train_seconds_range':[min(r['train_seconds'] for r in records),max(r['train_seconds'] for r in records)]}
        if phase=='n3_screen':
            assert len(jobs)==1234;assert len({j['route_id'] for j in jobs})==617
            for task in ('memory','addition'):
                q=[r for r in records if r['task']==task];st={'n':len(q),'validation_max':max(r['validation_acc'] for r in q),'validation_median':statistics.median(r['validation_acc'] for r in q),'spearman_min_depth_query_norm':rank_corr([r['min_depth'] for r in q],[r['init_query_grad_norm'] for r in q]),'by_depth':{}}
                for depth in sorted(set(r['min_depth'] for r in q)):
                    z=[r for r in q if r['min_depth']==depth];st['by_depth'][str(depth)]={'n':len(z),'query_grad_median':statistics.median(r['init_query_grad_norm'] for r in z),'query_grad_range':[min(r['init_query_grad_norm'] for r in z),max(r['init_query_grad_norm'] for r in z)],'input_grad_median':statistics.median(r['init_input_grad_norm'] for r in z),'validation_median':statistics.median(r['validation_acc'] for r in z),'validation_max':max(r['validation_acc'] for r in z)}
                stats[task]=st
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with (a.out/'all_new_runs.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    with gzip.open(a.out/'all_new_runs_raw.jsonl.gz','wt',encoding='utf-8') as f:
        for r in raw:f.write(json.dumps(r,separators=(',',':'))+'\n')
    (a.out/'screen_summary.json').write_text(json.dumps(stats,indent=2));(a.out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
