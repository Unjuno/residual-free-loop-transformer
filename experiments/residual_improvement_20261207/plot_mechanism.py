"""Plot recorded posthoc diagnostic arrays; no new model evaluation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
study=root.parent/'information_preservation_20261207'
rows=json.loads((study/'query_probe/summary.json').read_text())['rows']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12.6,4.8))
for i,method in enumerate(('aux003','aux010','aux100')):
    group=[r for r in rows if r['method']==method]
    for offset,color,label,key in ((-.17,'#287995','Question-ID decoding','aux'),(.17,'#ce6740','Memory retrieval','main')):
        values=np.array([r['auxiliary_metrics_by_layer'][-1]['start_accuracy_percent'] if key=='aux' else r['accuracy_percent'] for r in group])
        x=i+offset
        axes[0].bar(x,values.mean(),width=.28,color=color,alpha=.7,label=label if i==0 else None,zorder=2)
        axes[0].scatter(x+np.linspace(-.04,.04,3),values,color='black',s=21,zorder=3)
axes[0].set(xticks=range(3),xticklabels=['0.03','0.1','1.0'],xlabel='Auxiliary-loss weight',ylabel='Probe accuracy (%)',ylim=(0,108),
            title='Question decoding improves; retrieval does not')
axes[0].legend(loc='center right',frameon=False)
axes[0].grid(axis='y',alpha=.2,zorder=0)
colors={'native':'#687480','aux003':'#a18c35','aux010':'#287995','aux100':'#8d4e8a','residual':'#4e875a'}
labels={'native':'Plain','aux003':'Auxiliary 0.03','aux010':'Auxiliary 0.1','aux100':'Auxiliary 1.0','residual':'Residual'}
for method,color in colors.items():
    vals=np.array([[d['normalized_variance']['median'] for d in r['query_variation_by_depth']] for r in rows if r['method']==method])
    for row in vals:
        axes[1].plot(range(9),row,color=color,alpha=.25,lw=.7)
    axes[1].plot(range(9),np.median(vals,axis=0),color=color,marker='o',ms=3,lw=1.7,label=labels[method])
axes[1].set(yscale='log',xlabel='Sublayer (0 = embedding)',ylabel='Normalized question-state variance',
            title='Question-dependent states can be maintained',xticks=range(9),ylim=(1e-16,2))
axes[1].legend(loc='lower left',fontsize=9,frameon=False)
axes[1].grid(alpha=.15)
fig.suptitle('Information retention is not successful memory lookup',fontsize=14,y=1.04)
fig.text(.12,-.035,'Fixed 16 worlds x 16 questions; 3 seeds per method. Exploratory probe, not confirmatory Test. CPU FP32, batch 16.',fontsize=9)
fig.tight_layout()
for suffix in ('png','svg'):
    fig.savefig(root/'figures'/('information_vs_retrieval.'+suffix),dpi=180,bbox_inches='tight')
