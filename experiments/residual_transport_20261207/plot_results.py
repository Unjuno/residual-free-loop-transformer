"""Plots raw paired seeds and predeclared intervals; no training/evaluation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import transport as tr

LABELS = {'native':'Plain: exact backward', 'residual':'Ordinary residual', 'lr2':'Plain: learning rate x2',
          'raw_all':'Raw backward addition', 'raw_gain_all':'Raw-norm gain only',
          'normadd_all':'Norm-preserving addition', 'ortho_all':'Orthogonal: all tokens',
          'ortho_query':'Orthogonal: query only', 'ortho_floor_query':'Orthogonal + floor: query',
          'floor_gain_query':'Floor gain only: query'}


def save(fig, name):
    directory = Path('figures')
    directory.mkdir(exist_ok=True)
    fig.savefig(directory/(name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(directory/(name+'.svg'), bbox_inches='tight')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    rows = [json.loads(p.read_text()) for p in sorted(Path('runs/discovery').glob('*.json'))]
    fig, axes = plt.subplots(1,3,figsize=(15,5.8),sharey=True)
    for ax, (task, metric, title) in zip(axes, [('memory','val','Memory ID'),('addition','val','Mod4 ID'),('addition','ood_val','Mod4 OOD')]):
        for j, method in enumerate(tr.METHODS):
            group = sorted((r for r in rows if r['task']==task and r['method']==method),key=lambda r:r['seed'])
            values = np.array([100*r[metric][0]/r[metric][1] for r in group])
            color = '#d56931' if method=='residual' else '#27688f'
            ax.scatter(values,j+np.linspace(-.13,.13,len(values)),s=32,c=color,alpha=.55,zorder=2)
            ax.scatter(values.mean(),j,marker='D',s=39,c='#20262c',zorder=3)
        ax.set(xlim=(-2,102),title=title,xlabel='Validation accuracy (%)',yticks=range(len(tr.METHODS)))
        ax.grid(axis='x',alpha=.2)
    axes[0].set_yticklabels([LABELS[m] for m in tr.METHODS])
    axes[0].invert_yaxis()
    fig.suptitle('Discovery: 10 methods x 3 paired seeds per task',fontsize=14,y=1.02)
    fig.text(.28,-.02,'Dots: every seed. Diamonds: means. 1,800 updates, batch 16; validation only.',fontsize=10)
    fig.tight_layout()
    save(fig,'discovery')
    summary_file=Path('summary/confirmation/summary.json')
    if not summary_file.exists():
        return
    summary=json.loads(summary_file.read_text())
    selected=summary['selected_method']
    seeds=tr.SEEDS['confirmation']
    scores=json.loads(Path('summary/confirmation/test_scores.json').read_text())
    lookup={(r['task'],r['seed'],r['method']):r for r in scores}
    methods=('native',selected,'residual')
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),sharey=True)
    for ax,(task,metric,title) in zip(axes,[('addition','ood_test','Mod4 OOD Test'),('addition','test','Mod4 ID Test'),('memory','test','Memory ID Test')]):
        values=np.array([[100*lookup[(task,seed,m)]['scores'][metric][0]/2048 for m in methods] for seed in seeds])
        for row in values:
            ax.plot(range(3),row,color='#a9b2b9',alpha=.55,lw=1,zorder=1)
        for j,color in enumerate(('#3f718c','#d56931','#4e875a')):
            ax.scatter(np.full(len(seeds),j),values[:,j],s=24,color=color,alpha=.75,zorder=2)
            ax.scatter(j,values[:,j].mean(),marker='D',s=60,c='black',zorder=3)
        ax.set(title=title,xticks=range(3),xticklabels=['Plain','Selected','Residual'],ylim=(-2,102))
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Accuracy (%)')
    fig.suptitle('Independent confirmation: 10 new paired seeds',fontsize=14)
    fig.text(.16,-.02,f'Selected: {LABELS[selected]}. Same method on both tasks; Test n=2,048 per endpoint.',fontsize=10)
    fig.tight_layout()
    save(fig,'confirmation_seeds')

    fig,ax=plt.subplots(figsize=(10,5.2))
    names=[]
    for control in ('native','residual'):
        for endpoint in ('addition_ood','addition_id','memory_id'):
            row=summary['comparisons'][control][endpoint]
            j=len(names)
            name={'addition_ood':'Mod4 OOD','addition_id':'Mod4 ID','memory_id':'Memory ID'}[endpoint]
            names.append(f'{name} vs {"plain" if control=="native" else "residual"}')
            mean,low,high=row['mean_delta_pp'],row['ci_lower_pp'],row['ci_upper_pp']
            ax.errorbar(mean,j,xerr=[[mean-low],[high-mean]],fmt='o',color='#27688f' if control=='native' else '#d56931',capsize=4,lw=1.7)
    ax.axvline(0,color='black',lw=1)
    ax.set(yticks=range(6),yticklabels=names,xlabel='Selected minus comparator (percentage points)',
           title='Paired mean differences with predeclared adjusted intervals')
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.2)
    fig.text(.25,-.02,'99.1667% paired-t intervals; 6 comparisons, nominal 95% family coverage; 10 seeds.',fontsize=9)
    fig.tight_layout()
    save(fig,'confirmation_intervals')


if __name__=='__main__':
    main()
