"""Plot fixed per-seed results and the four prespecified paired contrasts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    summary = json.loads(Path('summary.json').read_text())
    modes = ['bp', 'two', 'teacher', 'phase', 'state', 'shuffled']
    labels = ['Full BP', 'Two-round', 'Teacher', 'Phase', 'State', 'Shuffled']
    colors = ['#334155', '#64748b', '#d97706', '#7c3aed', '#007f8b', '#c2416d']
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.7), gridspec_kw={'width_ratios':[1,1,1.25]})
    for ax, task, metric, title in zip(axes[:2], ['memory','addition'], ['id','ood'], ['Memory: ID accuracy','Mod4: OOD accuracy']):
        vals = [next(p for p in summary['panels'] if p['task']==task and p['mode']==m)[metric]['values'] for m in modes]
        boxes = ax.boxplot(vals, tick_labels=labels, patch_artist=True, widths=.6, showfliers=False,
                           medianprops={'color':'black','linewidth':1.5})
        for b, color in zip(boxes['boxes'], colors):
            b.set(facecolor=color, alpha=.18, edgecolor=color)
        for j, (v, color) in enumerate(zip(vals, colors), 1):
            ax.scatter(j+np.linspace(-.16,.16,len(v)), v, color=color, s=24, alpha=.8, zorder=3)
            ax.scatter(j, np.mean(v), color=color, marker='D', s=45, edgecolor='white', zorder=4)
        ax.set(title=title, ylabel='Accuracy (%)', ylim=(-2,103))
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=.17)
    ax = axes[2]
    contrast_labels = ['OOD: State - Phase', 'OOD: State - Shuffled', 'OOD: State - BP', 'Memory: State - BP']
    for j, (row, label) in enumerate(zip(summary['primary_contrasts'], contrast_labels)):
        ax.plot([row['ci_lower'], row['ci_upper']], [j,j], color='#007f8b', lw=2)
        ax.scatter(row['deltas'], np.full(10,j)+np.linspace(-.09,.09,10), color='#94a3b8', s=16, alpha=.8)
        ax.scatter(row['mean'],j,color='#007f8b',marker='D',s=55,zorder=4)
    ax.axvline(0,color='#334155',lw=1)
    ax.set_yticks(range(4), contrast_labels)
    ax.set_ylim(3.5,-.5)
    ax.set_title('Paired differences across 10 seeds')
    ax.set_xlabel('Percentage points; corrected 98.75% intervals')
    ax.grid(axis='x',alpha=.17)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('State-conditioned allocation: fixed 120-run validation panel',fontsize=15,y=1.01)
    fig.text(.01,-.03,'Dots: individual seeds. Diamonds: means. Boxes: median and quartiles. Fixed 512-example validation sets; no Test.\nCPU FP32 / width 32 / 8 sublayers / batch 16 / 1,800 updates. Same seeds and training streams across methods.',fontsize=10,color='#475569')
    fig.tight_layout()
    for ext in ('png','svg'):
        path=Path('results.'+ext)
        assert not path.exists()
        fig.savefig(path,dpi=180,bbox_inches='tight')


if __name__ == '__main__':
    main()
