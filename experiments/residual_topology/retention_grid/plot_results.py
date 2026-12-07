"""Plot exact saved summaries; does not select policies or generate test data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
out=Path('figures'); out.mkdir(exist_ok=True)
discovery=json.loads(Path('summary/discovery/summary.json').read_text())
grid=discovery['grid']
groups=[('memory',0,'Memory: local residual OFF','id_accuracy'),
        ('memory',1,'Memory: local residual ON','id_accuracy'),
        ('addition',0,'Mod4 OOD: local residual OFF','ood_accuracy'),
        ('addition',1,'Mod4 OOD: local residual ON','ood_accuracy')]
fractions=[0,.25,.5,.75,1]
fig,axs=plt.subplots(4,2,figsize=(11,18),constrained_layout=True)
for row,(task,local,title,metric) in enumerate(groups):
    for col,counter in enumerate([False,True]):
        ax=axs[row,col]
        values=np.full((5,5),np.nan)
        for g in grid:
            if (g['task'],g['local'],g['reset_counter'])==(task,local,counter):
                values[fractions.index(g['retain_m']),fractions.index(g['retain_v'])]=g[metric]['mean'] if not g['n_failed'] else np.nan
        im=ax.imshow(values,vmin=0,vmax=100,cmap='viridis',origin='lower',aspect='equal')
        for i,j in np.ndindex(values.shape):
            v=values[i,j]
            ax.text(j,i,f'{v:.1f}' if np.isfinite(v) else 'FAIL',ha='center',va='center',color='white' if v<60 else 'black',fontsize=10)
        ax.set_xticks(range(5),[0,25,50,75,100]);ax.set_yticks(range(5),[0,25,50,75,100])
        ax.set_xlabel('Second-moment state retained (%)')
        ax.set_ylabel('First-moment state retained (%)')
        ax.set_title(title+'\nCounter '+('RESET' if counter else 'KEPT'),fontsize=11)
fig.suptitle('All 50 optimizer-state policies in four settings\nValidation accuracy (%), mean across 3 new paired seeds; exploratory',fontsize=16)
fig.colorbar(im,ax=axs,shrink=.55,label='Validation accuracy (%)')
fig.savefig(out/'retention_grid_validation.png',dpi=160)
fig.savefig(out/'retention_grid_validation.svg')
plt.close(fig)

cp=Path('summary/confirmation/summary.json')
if cp.exists():
    summary=json.loads(cp.read_text())
    if 'primary' in summary:
        colors={'m100_v100_c0':'#6c757d','m000_v000_c1':'#1675b6',summary['selected_policy_id']:'#c6531a'}
        labels={'m100_v100_c0':'Baseline','m000_v000_c1':'Full reset'}
        labels[summary['selected_policy_id']]='Full reset (selected)' if summary['selected_policy_id']=='m000_v000_c1' else 'Selected partial retention'
        fig,axs=plt.subplots(1,2,figsize=(12,5.2),constrained_layout=True)
        for ax,key,title in zip(axs,['id_correct','ood_correct'],['ID Test','OOD Test']):
            for value in summary['primary']:
                x=np.arange(1,len(value[key])+1)
                ax.plot(x,100*np.array(value[key])/2048,'o-',color=colors[value['policy_id']],lw=1.5,label=labels[value['policy_id']])
            ax.set_title(title);ax.set_ylim(0,103);ax.set_xticks(np.arange(1,11));ax.set_xlabel('Independent confirmation seed (index)')
            ax.set_ylabel('Accuracy (%)');ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
        fig.suptitle('Fresh confirmation: every seed retained\n2,048 common examples per Test split; n = 10 paired training seeds',fontsize=14)
        fig.savefig(out/'confirmation_all_seeds.png',dpi=170)
        fig.savefig(out/'confirmation_all_seeds.svg')
        plt.close(fig)
print('Saved plots from exact summaries.')
