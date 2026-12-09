"""Verify frozen training artifacts, lock time-budget matching, then evaluate fresh Test."""
import hashlib,json,math,statistics,sys,itertools
from pathlib import Path
import numpy as np, torch
from scipy.stats import t
from torch.nn.attention import sdpa_kernel,SDPBackend
import early as e, pilot, train_feedback as tf
R=e.ROOT

def read(p):return json.loads(Path(p).read_text())
def hash_rows(b):
    a=[x.detach().contiguous().numpy() for x in b]
    return [hashlib.sha256(b''.join(x[i].tobytes() for x in a)).digest() for i in range(len(a[-1]))]
def eq(a,b):return math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-12)
def verify_trace(row,expected,schedule):
    arm=row['arm'];count={k:0 for k in e.COUNTS};approx=[];cpu=wall=0.
    assert len(row['trace'])==row['steps']
    for i,x in enumerate(row['trace'],1):
        mode='hybrid_010' if arm=='hybrid' or (arm=='early_adapt' and i<=e.CUTOFF) else 'k4' if (arm=='early_fixed' and i<=e.CUTOFF) or i in schedule else 'bp'
        assert x['step']==i and x['mode']==mode and x['batch_sha']==expected[i-1]
        assert all(math.isfinite(x[k]) and x[k]>=0 for k in ('loss','grad_norm','cpu','wall','data_cpu','data_wall','diagnostic_cpu'))
        k=x['rounds'];p=0
        if mode=='bp':assert k==0 and x['stop']=='full_bp' and not x['ratios'];c=(0,0,0,1,0)
        else:
            if mode=='k4':assert k==4 and x['stop']=='fixed' and not x['ratios']
            else:
                assert 2<=k<=4 and len(x['ratios'])==k and all(math.isfinite(v) and v>=0 for v in x['ratios'])
                crosses=[j for j,v in enumerate(x['ratios'],1) if j>=2 and v<=.1]
                if crosses:assert k==crosses[0] and x['stop']=='threshold'
                else:assert k==4 and x['stop']=='exact_prefix_fallback';p=4
            c=(k*(17-k)//2+p,9,1,0,p)
        assert tuple(x[q] for q in e.COUNTS)==c
        for q,v in zip(e.COUNTS,c):count[q]+=v
        if x['stop']=='threshold' or mode=='k4':approx.append(i)
        assert (x['diagnostic'] is not None)==(mode!='bp' and i in e.CHECKS)
        if x['diagnostic'] is not None:
            d=x['diagnostic'];assert eq(d['relative_error'],d['absolute_error']/max(d['reference_norm'],1e-30));assert -1.000001<=d['cosine']<=1.000001
        cpu+=x['cpu']+x['data_cpu'];wall+=x['wall']+x['data_wall']
        if i==e.STEPS:assert eq(cpu,row['final']['cpu']) and eq(wall,row['final']['wall'])
        if arm=='bp' and i>=e.STEPS and i%100==0:
            ck=next(c for c in row['checkpoints'] if c['step']==i);assert eq(cpu,ck['cpu']) and eq(wall,ck['wall']) and e.sha(R/'runs'/ck['path'])==ck['sha256']
    assert count==row['counts'] and approx==row['approx']

def ci(ds,coverage):
    a=np.asarray(ds,dtype=float);se=float(a.std(ddof=1)/np.sqrt(len(a)));mult=float(t.ppf((1+coverage)/2,len(a)-1));m=float(a.mean())
    return dict(n=len(a),mean_pp=m,median_pp=float(np.median(a)),se_pp=se,t_multiplier=mult,ci_pp=[m-mult*se,m+mult*se],wins=int((a>0).sum()),ties=int((a==0).sum()),losses=int((a<0).sum()),per_seed_pp=a.tolist())
def summary(rows):
    result={};n=len(e.SEEDS)
    for arm in e.MODES:
        a=[rows[s,arm] for s in e.SEEDS];bp=[rows[s,'bp'] for s in e.SEEDS]
        result[arm]=dict(id_counts=[r['test'][0] for r in a],ood_counts=[r['ood_test'][0] for r in a],id_mean=float(np.mean([100*r['test'][0]/r['test'][1] for r in a])),ood_mean=float(np.mean([100*r['ood_test'][0]/r['ood_test'][1] for r in a])),approx=[len(r['approx']) for r in a],after_300=[sum(v>300 for v in r['approx']) for r in a],cpu_sec=[r['final']['cpu'] for r in a],wall_sec=[r['final']['wall'] for r in a],cpu_ratio=[r['final']['cpu']/b['final']['cpu'] for r,b in zip(a,bp)],wall_ratio=[r['final']['wall']/b['final']['wall'] for r,b in zip(a,bp)],time_match=[r.get('time_match') for r in a])
    primary=[('early_adapt','bp','ood_test'),('early_adapt','bp','test'),('early_fixed','bp','ood_test'),('early_fixed','bp','test'),('early_adapt','random_early','ood_test'),('random_early','random_late','ood_test')]; contrasts=[]
    for a,b,k in primary+[('hybrid','bp','ood_test'),('early_adapt','hybrid','ood_test'),('early_fixed','random_early','ood_test'),('random_early','bp','ood_test'),('random_late','bp','ood_test')]:
        d=[100*(rows[s,a][k][0]-rows[s,b][k][0])/rows[s,a][k][1] for s in e.SEEDS]
        p=(a,b,k) in primary;contrasts.append(dict(arm=a,ref=b,metric=k,primary=p,**ci(d,1-.05/6 if p else .95)))
    decision={}
    for arm in ('early_adapt','early_fixed'):
        o=next(c for c in contrasts if c['arm']==arm and c['ref']=='bp' and c['metric']=='ood_test');i=next(c for c in contrasts if c['arm']==arm and c['ref']=='bp' and c['metric']=='test');r=float(np.median(result[arm]['cpu_ratio']))
        decision[arm]=dict(ood_gain_gt2=o['mean_pp']>2,ood_superiority=o['ci_pp'][0]>0,id_noninferior=i['ci_pp'][0]>-2,cpu_ratio_median=r,cost_gate=r<=1.10,adopt=o['mean_pp']>2 and o['ci_pp'][0]>0 and i['ci_pp'][0]>-2 and r<=1.10)
    return result,contrasts,decision

def main():
    pilot.worker();assert (R/'train.exit').read_text().strip()=='0';p=read(R/'protocol.json');c=read(R/'completion.json');assert c['protocol_sha256']==e.sha(R/'protocol.json') and c['seeds']==10
    assert p==json.loads(json.dumps(e.protocol()));assert not list((R/'runs').glob('*.failure.txt'));assert len(list((R/'runs').glob('*.json')))==60
    val=pilot.sample(np.random.default_rng(e.VAL),512,'addition');ood=pilot.sample(np.random.default_rng(e.OOD),512,'addition',True)
    rows={};matches=[];comparisons=[];eval_n=0;reused_diag=0;physical=0;logical=0;local={k:0 for k in e.COUNTS};logical_diag=physical_diag=0
    with sdpa_kernel(SDPBackend.MATH):
        for s in e.SEEDS:
            rng=np.random.default_rng(700000+s);expected=[];chain=hashlib.sha256();initial=pilot.digest(tf.setup(s)[2])
            for i in range(1,e.EXTEND+1):
                b=pilot.sample(rng,16,'addition');bh=pilot.digest(b);expected.append(bh);chain.update(bytes.fromhex(bh))
                if i==e.STEPS:final_stream=chain.hexdigest()
            h=read(R/'runs'/f'{s}_hybrid.json');n=sum(v<=e.CUTOFF for v in h['approx']);r=np.random.default_rng(np.random.SeedSequence([s,26001]));schedules={'random_early':set(r.choice(np.arange(1,301),size=n,replace=False).tolist()),'random_late':set(r.choice(np.arange(301,1801),size=n,replace=False).tolist())}
            for arm in e.MODES:
                row=read(R/'runs'/f'{s}_{arm}.json');assert (row['seed'],row['arm'],row['initial'],row['params'])==(s,arm,initial,51424);assert row['steps']==(3600 if arm=='bp' else 1800);assert row['final']['stream']==final_stream
                schedule=schedules.get(arm,set());assert set(row['schedule'])==schedule
                verify_trace(row,expected,schedule);assert e.sha(R/'runs'/row['final']['path'])==row['final']['sha256']
                m,_,ps,_=tf.setup(s);m.load_state_dict(torch.load(R/'runs'/row['final']['path'],weights_only=True,map_location='cpu'));assert pilot.digest(ps)==row['final']['state_sha'];assert pilot.evaluate(m,val)==row['final']['id'] and pilot.evaluate(m,ood)==row['final']['ood'];eval_n+=2
                logical+=row['steps'];physical+=row['steps']-row['reused_prefix'];logical_diag+=sum(x['diagnostic'] is not None for x in row['trace']);physical_diag+=sum(x['diagnostic'] is not None for x in row['trace'][row['reused_prefix']:]);
                for k in e.COUNTS:local[k]+=sum(x[k] for x in row['trace'][row['reused_prefix']:])
                if arm=='early_adapt':assert row['trace'][:300]==h['trace'][:300]
                if arm in schedules:assert len(row['approx'])==n
                rows[s,arm]=row
            same=rows[s,'early_adapt']['final']['state_sha']==rows[s,'hybrid']['final']['state_sha'];comparisons.append(dict(seed=s,same_parameter_bytes=same,hybrid_later_approx=sum(i>300 for i in h['approx']),early_approx=n))
            bp=rows[s,'bp']['checkpoints']
            for arm in e.MODES[1:]:
                budget=rows[s,arm]['final']['cpu'];eligible=bp[0]['cpu']<=budget<=bp[-1]['cpu'];ck=max((x for x in bp if x['cpu']<=budget),key=lambda x:x['step'],default=None) if eligible else None
                matches.append(dict(seed=s,arm=arm,budget=budget,match=ck,status='matched' if ck else 'below_bp1800' if budget<bp[0]['cpu'] else 'above_bp3600'))
            print('audit seed',s,comparisons[-1],flush=True)
    assert logical==126000 and physical==123000 and eval_n==120
    # Selection based solely on measured CPU time, locked before constructing either Test.
    lock=dict(protocol_sha256=e.sha(R/'protocol.json'),matches=matches,final_sha256={f'{s}_{a}':r['final']['sha256'] for (s,a),r in rows.items()},seeds=[e.TEST,e.OODTEST],n=2048)
    assert not (R/'test_lock.json').exists();e.dump(R/'test_lock.json',lock)
    test=pilot.sample(np.random.default_rng(e.TEST),2048,'addition');oodtest=pilot.sample(np.random.default_rng(e.OODTEST),2048,'addition',True)
    evalsets={'val':set(hash_rows(val)),'ood_val':set(hash_rows(ood)),'test':set(hash_rows(test)),'ood_test':set(hash_rows(oodtest))};union=set.union(*evalsets.values());overlap={k:0 for k in evalsets};pair_overlap={a+'_'+b:len(evalsets[a]&evalsets[b]) for a,b in itertools.combinations(evalsets,2)}
    for s in e.SEEDS:
        rng=np.random.default_rng(700000+s)
        for _ in range(e.EXTEND):
            hit=set(hash_rows(pilot.sample(rng,16,'addition')))&union
            for k in overlap:overlap[k]+=len(hit&evalsets[k])
    assert not any(overlap.values()) and not any(pair_overlap.values())
    evaluated={};extra=set();table=[]
    def evaluate(s,path,digest):
        assert e.sha(R/'runs'/path)==digest
        m,_,_,_=tf.setup(s);m.load_state_dict(torch.load(R/'runs'/path,weights_only=True,map_location='cpu'));return dict(test=pilot.evaluate(m,test),ood_test=pilot.evaluate(m,oodtest))
    with sdpa_kernel(SDPBackend.MATH):
        for (s,a),r in rows.items():
            r.update(evaluate(s,r['final']['path'],r['final']['sha256']));evaluated[s,a]=dict(test=r['test'],ood_test=r['ood_test']);table.append(dict(seed=s,arm=a,**evaluated[s,a],approx=len(r['approx']),cpu=r['final']['cpu'],wall=r['final']['wall']))
        for match in matches:
            s,a=match['seed'],match['arm'];r=rows[s,a];ck=match['match'];r['time_match']=dict(status=match['status'])
            if ck is not None:
                key=(s,ck['step']);
                if key not in evaluated:
                    evaluated[key]=evaluated[s,'bp'] if ck['step']==1800 else evaluate(s,ck['path'],ck['sha256'])
                    if ck['step']!=1800:extra.add(key)
                rr=evaluated[key];r['time_match'].update(step=ck['step'],cpu=ck['cpu'],bp_test=rr['test'],bp_ood_test=rr['ood_test'],ood_delta_pp=100*(r['ood_test'][0]-rr['ood_test'][0])/2048,id_delta_pp=100*(r['test'][0]-rr['test'][0])/2048)
    stats,contrasts,decisions=summary(rows)
    audit=dict(passed=True,logical_updates=logical,physical_updates=physical,main_logical_updates=108000,main_physical_updates=105000,extension_updates=18000,reused_prefix_updates=3000,physical_gradient_diagnostics=physical_diag,logical_gradient_diagnostics=logical_diag,local_counts_physical=local,preflight_updates=6,models=60,weights_verified=60,validation_metrics=120,stop_records=126000,streams=10,train_example_draws_regenerated=10*3600*16,exact_ordered_overlap=overlap,eval_pair_overlap=pair_overlap,eval_unique_sizes={k:len(v) for k,v in evalsets.items()},test_models=60+len(extra),test_metrics=2*(60+len(extra)),matched_extra_models=len(extra),test_lock_sha256=e.sha(R/'test_lock.json'),test_batch_sha=[pilot.digest(test),pilot.digest(oodtest)],hybrid_vs_early=comparisons,limitations='Record and final-weight audit, not complete optimizer replay; no semantic duplicate check. Diagnostics sampled, not all approximate steps; time-match observational CPU time and fixed checkpoints.')
    e.dump(R/'audit.json',audit);e.dump(R/'test_counts.json',table);e.dump(R/'summary.json',dict(audit=audit,stats=stats,contrasts=contrasts,decisions=decisions));print(json.dumps({'audit':audit,'means':{k:(v['id_mean'],v['ood_mean'],np.median(v['cpu_ratio'])) for k,v in stats.items()},'contrasts':contrasts,'decisions':decisions},indent=2),flush=True)
if __name__=='__main__':main()
