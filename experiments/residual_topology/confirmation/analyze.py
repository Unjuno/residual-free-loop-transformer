"""Evaluate every fixed checkpoint once, only after the locked training panel is complete."""
import csv, hashlib, itertools, json, math, statistics as st, time
from pathlib import Path
import numpy as np, torch
from scipy.stats import t, binomtest
from torch.nn import functional as F
import pilot, confirm

def load():
    protocol=json.loads(Path('protocol.json').read_text()); assert protocol['status']=='fixed before training'
    assert all(confirm.sha(p)==h for p,h in protocol['source_hashes'].items())
    rows=[]
    for task,seed,cell,out in protocol['jobs']:
        p=Path(out)/f'{task}_{seed}_{cell}.json';r=json.loads(p.read_text())
        assert (r['task'],r['seed'],r['cell'])==(task,seed,cell)
        assert r['updates']==confirm.STEPS and r['failure'] is None and r['params']==51424
        assert r['weights_sha256']==confirm.sha(p.with_suffix('.pt'));r['path']=str(p.with_suffix('.pt'));rows.append(r)
    assert len(rows)==100
    for task,seed in itertools.product(confirm.CONFIGS,confirm.SEEDS):
        g=[r for r in rows if (r['task'],r['seed'])==(task,seed)];assert len({(r['initial_sha256'],r['stream_sha256'],r['params']) for r in g})==1
        rng=np.random.default_rng(700000+seed);chain=hashlib.sha256()
        for _ in range(confirm.STEPS):chain.update(bytes.fromhex(pilot.digest(pilot.sample(rng,pilot.BATCH,task))))
        assert chain.hexdigest()==g[0]['stream_sha256']
    return protocol,rows

def evaluate(m,b):
    with torch.no_grad():z=torch.cat([m(tuple(x[i:i+64] for x in b)) for i in range(0,len(b[-1]),64)])
    p=z.argmax(-1); correct=int((p==b[-1]).sum());return [correct,len(p),float(F.cross_entropy(z,b[-1]))],p.numpy(),z

def paired(vals):
    x=np.asarray(vals,dtype=float);n=len(x);mean=float(x.mean());sd=float(x.std(ddof=1));half=float(t.ppf(1-.05/(2*4),n-1)*sd/math.sqrt(n))
    perms=np.asarray(list(itertools.product((-1.,1.),repeat=n)))
    p=float(np.mean(np.abs(perms@x/n)>=abs(mean)-1e-12));nonzero=x[x!=0]
    return dict(n=n,differences=x.tolist(),mean=mean,sd=sd,simultaneous_t_ci=[mean-half,mean+half],positive=int((x>0).sum()),negative=int((x<0).sum()),ties=int((x==0).sum()),sign_flip_p_two_sided=p,sign_flip_bonferroni_p=min(1.,4*p),sign_test_p=float(binomtest(int((nonzero>0).sum()),len(nonzero)).pvalue) if len(nonzero) else 1.)

def groups(rows):
    for task,cs in confirm.CONFIGS.items():
        for cell in cs:
            g=sorted([r for r in rows if (r['task'],r['cell'])==(task,cell)],key=lambda r:r['seed']);assert len(g)==10
            yield task,cell,g

def acc(x):return 100*x[0]/x[1]
def summary(rows):
    out=[]
    for task,cell,g in groups(rows):
        d=[x for r in g for x in r['diagnostics']];test=[acc(r['test']) for r in g];ood=[acc(r['ood_test']) for r in g if r['ood_test'] is not None];ups=[r['restricted_updates95'] for r in g];times=[r['train_seconds'] for r in g]
        out.append(dict(task=task,cell=cell,test=test,test_mean=st.mean(test),test_min=min(test),test_max=max(test),ood=ood,ood_mean=st.mean(ood) if ood else None,success95=sum(x>=95 for x in test),first95=[r['first95'] for r in g],restricted_updates95=ups,restricted_mean=st.mean(ups),reached95=sum(r['first95'] is not None for r in g),train_seconds_median=st.median(times),train_seconds_range=[min(times),max(times)],clip_fraction_mean=st.mean(r['clip_count']/r['updates'] for r in g),gradient_cos_median=st.median(x['gradient_cos'] for x in d),actual_descent_cos_median=st.median(x['actual_descent_cos'] for x in d),actual_descent_dot_nonpositive=sum(x['actual_descent_dot']<=0 for x in d),actual_loss_increase=sum(x['same_batch_loss_delta']>0 for x in d),diag_n=len(d)))
    return out

def input_fingerprints(b):
    # Full visible ordered input, not label. No semantic-equivalence or near-duplicate assertion.
    a=np.concatenate([x.detach().numpy().reshape(len(b[-1]),-1).view(np.uint8).reshape(len(b[-1]),-1) for x in b[:-1]],axis=1)
    return {hashlib.sha256(x.tobytes()).digest() for x in a}

def check_split(task,sets):
    # Each fixed eval set checked for exact ordered input overlap against every training example.
    named={k:input_fingerprints(b) for k,b in sets.items()};pairs={f'{a}:{b}':len(named[a]&named[b]) for a,b in itertools.combinations(named,2)}
    overlaps={k:0 for k in named}
    for seed in confirm.SEEDS:
        rng=np.random.default_rng(700000+seed)
        for _ in range(confirm.STEPS):
            s=input_fingerprints(pilot.sample(rng,pilot.BATCH,task))
            for k,v in named.items():overlaps[k]+=len(s&v)
    return dict(eval_pair_overlap=pairs,train_overlap=overlaps)

def main():
    pilot.worker();start=time.perf_counter();p,rows=load();out=Path('summary');out.mkdir(exist_ok=False)
    (out/'evaluation_lock.json').write_text(json.dumps(dict(source_sha256=confirm.sha(__file__),protocol_sha256=confirm.sha('protocol.json'),weights={r['path']:r['weights_sha256'] for r in rows},test_seed=confirm.TEST_SEED,ood_test_seed=confirm.OOD_TEST_SEED,all_models=True,scipy=__import__('scipy').__version__),indent=2)+'\n')
    data={};split_audit={}
    for task in confirm.CONFIGS:
        test=pilot.sample(np.random.default_rng(confirm.TEST_SEED),2048,task);sets={'val':pilot.sample(np.random.default_rng(confirm.VAL_SEED),512,task),'test':test}
        if task=='addition':sets.update(ood_val=pilot.sample(np.random.default_rng(confirm.OOD_VAL_SEED),512,task,True),ood_test=pilot.sample(np.random.default_rng(confirm.OOD_TEST_SEED),2048,task,True))
        split_audit[task]=check_split(task,sets);data[task]=sets
    print('split audit',split_audit,flush=True)
    prediction={};deployment=[]
    for i,r in enumerate(rows,1):
        task,seed,cell=r['task'],r['seed'],r['cell'];m,mode,_,_=confirm.setup(task,cell,seed);assert pilot.digest(m.parameters())==r['initial_sha256'];m.load_state_dict(torch.load(r['path'],weights_only=True));m.eval()
        b=data[task]['test'];r['test'],pred,z=evaluate(m,b);key=f'{task}_{seed}_{cell}';prediction[key]=pred;r['ood_test']=None
        if task=='addition':r['ood_test'],pred,_=evaluate(m,data[task]['ood_test']);prediction[key+'_ood']=pred
        if task=='memory' and cell in ('G','F'):
            ref,_,_,_=confirm.setup(task,'A' if cell=='G' else 'B',seed);ref.load_state_dict(m.state_dict());ref.eval();_,_,zz=evaluate(ref,b);equal=bool(torch.equal(z,zz));assert equal;deployment.append(dict(seed=seed,cell=cell,bitwise_equal=equal,removed_surrogate_edge=cell=='G'))
        print(i,len(rows),task,seed,cell,r['test'],r['ood_test'],flush=True)
    for task,sets in data.items():
        for k,b in sets.items():
            if 'test' in k:prediction[f'{task}_{k}_target']=b[-1].numpy()
    np.savez_compressed(out/'test_predictions.npz',**prediction)
    for r in rows:
        task,seed,cell=r['task'],r['seed'],r['cell'];key=f'{task}_{seed}_{cell}';assert r['test'][0]==int((prediction[key]==prediction[task+'_test_target']).sum())
        if task=='addition':assert r['ood_test'][0]==int((prediction[key+'_ood']==prediction[task+'_ood_test_target']).sum())
    lookup={(r['task'],r['seed'],r['cell']):r for r in rows}
    contrasts={}
    for name,task,a,b,metric in [('memory_G_minus_A_test','memory','G','A','test'),('memory_A_minus_G_updates','memory','A','G','restricted_updates95'),('addition_E1_minus_E2_ood','addition','e6_8_off','e6_8_on','ood_test'),('addition_E1_minus_E3_ood','addition','e6_8_off','e2_8_on','ood_test')]:
        get=lambda r:r[metric] if metric=='restricted_updates95' else acc(r[metric]);contrasts[name]=paired([get(lookup[task,s,a])-get(lookup[task,s,b]) for s in confirm.SEEDS])
    summ=summary(rows);smap={(x['task'],x['cell']):x for x in summ};c=contrasts
    macc=c['memory_G_minus_A_test'];mup=c['memory_A_minus_G_updates'];e1=c['addition_E1_minus_E2_ood'];e2=c['addition_E1_minus_E3_ood'];base=smap['memory','A']['restricted_mean']
    decisions=dict(memory_accuracy_pass=macc['mean']>2 and macc['simultaneous_t_ci'][0]>0,memory_updates_pass=mup['mean']>.1*base and mup['simultaneous_t_ci'][0]>0 and macc['simultaneous_t_ci'][0]>-2,addition_pass=all(x['mean']>2 and x['simultaneous_t_ci'][0]>0 for x in (e1,e2)))
    res=dict(summary=summ,contrasts=contrasts,decisions=decisions,split_audit=split_audit,deployment=deployment,source_data_hashes={task:{k:pilot.digest(b) for k,b in sets.items()} for task,sets in data.items()})
    (out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    with (out/'all_runs.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    with (out/'counts.tsv').open('w') as f:
        f.write('task\tcell\tseeds\tval_correct_512\ttest_correct_2048\tood_test_correct_2048\tfirst95\tactual_loss_increase_of4\n')
        for task,cell,g in groups(rows):f.write('\t'.join([task,cell,','.join(str(r['seed']) for r in g),','.join(str(r['val'][0]) for r in g),','.join(str(r['test'][0]) for r in g),','.join(str(r['ood_test'][0]) if r['ood_test'] else '-' for r in g),','.join(str(r['first95']) if r['first95'] else '-' for r in g),','.join(str(sum(x['same_batch_loss_delta']>0 for x in r['diagnostics'])) for r in g)])+'\n')
    audit=dict(planned=100,completed=100,updates=sum(r['updates'] for r in rows),test_models=len(rows),ood_test_models=40,nonfinite_failures=0,verified_weight_hashes=100,paired_initial_stream_params=True,recomputed_stream_hashes=20,independent_split_exact_ordered_input_overlap=split_audit,recomputed_test_counts=True,preflight_count=20,deployment_bitwise_count=len(deployment),actual_update_diagnostics=sum(len(r['diagnostics']) for r in rows),wall_seconds=time.perf_counter()-start,hashes={p.name:confirm.sha(p) for p in out.iterdir() if p.is_file()})
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print('audit',audit,flush=True)
if __name__=='__main__':main()
