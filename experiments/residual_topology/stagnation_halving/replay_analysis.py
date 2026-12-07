"""Retrospective pruning schedules on the prior 128 saved branch trajectories; no new training."""
import argparse,itertools,json,statistics as st
from pathlib import Path
SCHEDULES={'1_10_50':[(1,4),(10,2),(50,1)],'10_25_50':[(10,4),(25,2),(50,1)],'25_50':[(25,2),(50,1)],'full50':[(50,1)]}

def simulate(ctx,sched):
    lookup={r['index']:{q['horizon']:q for q in r['curve']} for r in ctx['rows']};active=list(lookup);assert active==list(range(8));prev=spent=0;trace=[]
    full=min(active,key=lambda j:(lookup[j][50]['cal'][2],j))
    for h,n in sched:
        spent+=len(active)*(h-prev);prev=h;before=active
        if n==1:active=[min(active,key=lambda j:(lookup[j][h]['cal'][2],j))]
        else:active=[0]+sorted([j for j in active if j!=0],key=lambda j:(lookup[j][h]['cal'][2],j))[:n-1]
        trace.append(dict(horizon=h,candidates=before,surviving=active))
    selected=active[0];q=lookup[selected][100];base=lookup[0][100];fullq=lookup[full][100]
    diff=lambda x,y:100*(x[0]/x[1]-y[0]/y[1]);return dict(spent=spent,selected=selected,full50_selected=full,match_full50=selected==full,trace=trace,hold_loss_delta=q['hold'][2]-base['hold'][2],hold_id_pp=diff(q['hold'],base['hold']),hold_ood_pp=diff(q['ood'],base['ood']) if q['ood'] is not None else None,full50_hold_loss_delta=fullq['hold'][2]-base['hold'][2])

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);a=p.parse_args();d=Path(a.prior);rows=[]
    for f in sorted(d.glob('*.json')):
        r=json.loads(f.read_text())
        for c in r['contexts']:
            for name,sched in SCHEDULES.items():rows.append(dict(task=r['task'],seed=r['seed'],checkpoint=c['checkpoint'],schedule=name,**simulate(c,sched)))
    assert len(rows)==64
    summary=[]
    for t,s in itertools.product(('memory','addition'),SCHEDULES):
        g=[r for r in rows if (r['task'],r['schedule'])==(t,s)];assert len(g)==8
        summary.append(dict(task=t,schedule=s,n=len(g),spent=g[0]['spent'],full50_match=sum(r['match_full50'] for r in g),hold_improved=sum(r['hold_loss_delta']<0 for r in g),mean_id_pp=st.mean(r['hold_id_pp'] for r in g),mean_ood_pp=st.mean(r['hold_ood_pp'] for r in g) if t=='addition' else None,mean_loss_delta=st.mean(r['hold_loss_delta'] for r in g)))
    out=Path('replay_analysis.json');assert not out.exists();out.write_text(json.dumps(dict(schedules=SCHEDULES,rows=rows,summary=summary,new_training_updates=0,scope='retrospective previous 8 branches x 16 states; same calibration data at each horizon in prior experiment; cost hypothetical, no new training/test; evaluation at horizon100 (continued same branch)'),indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
