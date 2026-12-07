"""Plots raw paired seeds and predeclared intervals; no training/evaluation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import info as tr

LABELS = {'native':'Plain: no auxiliary loss', 'residual':'Ordinary residual', 'aux003':'Query reconstruction: 0.03', 'aux010':'Query reconstruction: 0.1', 'aux100':'Query reconstruction: 1.0', 'shuffle003':'Shuffled targets: 0.03', 'shuffle010':'Shuffled targets: 0.1', 'shuffle100':'Shuffled targets: 1.0'}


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
    fig.suptitle('Discovery: 8 methods x 3 paired seeds per task',fontsize=14,y=1.02)
    fig.text(.28,-.02,'Dots: every seed. Diamonds: means. 1,800 updates, batch 16; validation only.',fontsize=10)
    fig.tight_layout()
    save(fig,'discovery')


if __name__=='__main__':
    main()
