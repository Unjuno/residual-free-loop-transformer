"""Plot completed audited results; never train, evaluate, or run timing.

Creates results.png and results.pdf from summary.json and timing.json. Statistical
intervals come from the audit, and timing ranges are never presented as confidence
intervals. Four frozen timing states remain separate throughout.
"""
import hashlib
import json
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
ADAPTIVE = ('adapt_010', 'adapt_003', 'hybrid_010')
NAMES = {'adapt_010': 'Adaptive 0.10', 'adapt_003': 'Adaptive 0.03',
         'hybrid_010': 'Hybrid 0.10'}
COLORS = {'adapt_010': '#0072B2', 'adapt_003': '#D55E00', 'hybrid_010': '#009E73'}
STATES = (('memory', 0), ('memory', 1800), ('addition', 0), ('addition', 1800))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_inputs():
    summary = json.loads((ROOT / 'summary.json').read_text())
    timing = json.loads((ROOT / 'timing.json').read_text())
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    assert summary['audit']['passed'] is True and summary['audit']['completed'] == 112
    assert timing['complete'] is True
    assert summary['audit']['protocol_sha256'] == timing['protocol_sha256'] == sha(ROOT / 'protocol.json')
    assert protocol['eval_size'] == 512 and protocol['steps'] == 1800
    rows = {row['mode']: row for row in summary['stats'] if row['task'] == 'addition'}
    seeds = rows['bp']['seeds']
    assert len(seeds) == 6 and len(set(seeds)) == 6
    percentages = {}
    for mode in ('bp',) + tuple(f'k{k}' for k in range(9)) + ADAPTIVE:
        row = rows[mode]
        assert row['seeds'] == seeds and len(row['ood_counts']) == 6
        values = 100 * np.asarray(row['ood_counts'], dtype=float) / protocol['eval_size']
        assert np.isfinite(values).all() and ((0 <= values) & (values <= 100)).all()
        assert math.isclose(float(values.mean()), row['ood_mean_percent'], abs_tol=1e-10)
        percentages[mode] = values
    contrasts = {row['mode']: row for row in summary['contrasts'] if row['primary']}
    assert set(contrasts) == set(ADAPTIVE)
    for mode, row in contrasts.items():
        assert row['task'] == 'addition' and row['reference'] == 'bp' and row['metric'] == 'ood'
        assert row['n'] == 6 and len(row['per_seed_pp']) == 6
        assert math.isclose(row['coverage'], 1 - .05 / 3, abs_tol=1e-12)
        assert np.allclose(row['per_seed_pp'], percentages[mode] - percentages['bp'], atol=1e-10, rtol=0)
        lower, upper = row['interval_pp']
        assert lower <= row['mean_pp'] <= upper
    states = {(row['task'], row['step']): row for row in timing['states']}
    assert set(states) == set(STATES)
    assert timing['threads'] == 1 and timing['batch_size'] == 16
    assert timing['repeats'] == 7 and timing['calls_per_mode_repeat'] == 5
    ratios = {}
    for state_key, state in states.items():
        assert state['seed'] == 2026122500
        assert state['state_dict_sha256_before'] == state['state_dict_sha256_after']
        assert len(state['repeats']) == 7
        for mode in ADAPTIVE:
            paired = []
            for repeat in state['repeats']:
                candidate = repeat['modes'][mode]['calls']
                baseline = repeat['modes']['bp']['calls']
                assert len(candidate) == len(baseline) == 5
                a = np.mean([call['wall_seconds'] for call in candidate])
                b = np.mean([call['wall_seconds'] for call in baseline])
                assert np.isfinite(a) and np.isfinite(b) and min(a, b) > 0
                paired.append(float(a / b))
            recorded = state['summary'][mode]
            assert np.allclose(paired, recorded['paired_repeat_wall_ratios_vs_bp'], rtol=1e-12, atol=1e-12)
            assert math.isclose(float(np.median(paired)), recorded['paired_repeat_wall_ratio_summary']['median'], rel_tol=1e-12)
            ratios[state_key, mode] = np.asarray(paired)
    return summary, timing, percentages, contrasts, ratios


def style_axis(axis):
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.spines['left'].set_color('#8C9298')
    axis.spines['bottom'].set_color('#8C9298')
    axis.tick_params(colors='#303840', labelsize=10)
    axis.set_axisbelow(True)


def main():
    output_png, output_pdf = ROOT / 'results.png', ROOT / 'results.pdf'
    assert not output_png.exists() and not output_pdf.exists(), 'Preserve prior figure files before rerendering'
    summary, timing, percentages, contrasts, ratios = read_inputs()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 13, 'axes.titleweight': 'bold',
                         'axes.labelsize': 11, 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.5),
                             gridspec_kw={'width_ratios': [1.05, 1.05, 1.18]})
    fig.subplots_adjust(left=.055, right=.985, top=.78, bottom=.31, wspace=.48)
    for axis in axes:
        style_axis(axis)
    fig.suptitle('Adaptive residual-path depth: quality and compute', x=.055, y=.965,
                 ha='left', fontsize=21, fontweight='bold', color='#162838')
    fig.text(.055, .907, 'Validation-only experiment  |  14 arms  |  6 Mod4 seeds + 2 memory seeds  |  1,800 updates per run',
             ha='left', fontsize=12, color='#4C5864')

    # A: each gray line follows the same seed across the fixed-depth sweep.
    axis = axes[0]
    depth = np.arange(9)
    fixed = np.stack([percentages[f'k{k}'] for k in depth])
    for seed_index in range(fixed.shape[1]):
        axis.plot(depth, fixed[:, seed_index], color='#A8AEB4', alpha=.75,
                  linewidth=1.1, marker='o', markersize=3, zorder=1)
    axis.plot(depth, fixed.mean(axis=1), color='#245A81', marker='o', markersize=6,
              linewidth=2.7, zorder=3)
    bp_mean = float(percentages['bp'].mean())
    axis.axhline(bp_mean, color='#202830', linestyle='--', linewidth=1.7, zorder=2)
    axis.set(title='A  Fixed-depth sweep', xlabel='Number of local VJP rounds',
             ylabel='Mod4 OOD accuracy (%)', xlim=(-.25, 8.25), ylim=(0, 100))
    axis.set_xticks(depth)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.grid(axis='y', color='#E4E7EA', linewidth=.8)
    axis.legend(handles=[Line2D([0], [0], color='#A8AEB4', marker='o', markersize=3,
                                linewidth=1.1, label='Individual paired seed'),
                         Line2D([0], [0], color='#245A81', marker='o', linewidth=2.7,
                                label='Fixed-depth mean'),
                         Line2D([0], [0], color='#202830', linestyle='--', linewidth=1.7,
                                label=f'BP mean ({bp_mean:.1f}%)')],
                loc='lower right', frameon=True, facecolor='white', framealpha=.93,
                edgecolor='#DDE1E5', fontsize=9)
    axis.text(0, -.21, 'Gray lines: same 6 seeds across all depths.\nThis fixed-depth sweep is exploratory.',
              transform=axis.transAxes, fontsize=9.5, color='#56616C', va='top')

    # B: paired seed differences; use the audit's simultaneous-confidence intervals.
    axis = axes[1]
    axis.axvline(0, color='#202830', linestyle='--', linewidth=1.5)
    axis.axvline(-2, color='#A45D56', linestyle=':', linewidth=1.4)
    extent = [-2., 0.]
    for i, mode in enumerate(ADAPTIVE):
        row = contrasts[mode]
        mean = row['mean_pp']
        lower, upper = row['interval_pp']
        differences = np.asarray(row['per_seed_pp'])
        extent.extend([lower, upper, *differences])
        # Fixed vertical offsets make coincident seed values visible. They do not
        # represent another outcome or a distribution estimate.
        offsets = np.linspace(-.055, .055, 6) - .17
        axis.scatter(differences, i + offsets, color='#9AA2AB', edgecolors='white',
                     linewidths=.5, s=28, alpha=.85, zorder=3)
        axis.errorbar(mean, i + .03, xerr=[[mean-lower], [upper-mean]], fmt='o',
                      color=COLORS[mode], markersize=7, elinewidth=2.2, capsize=5, zorder=4)
    pad = max(2., .09 * (max(extent)-min(extent)))
    axis.set_xlim(min(extent)-pad, max(extent)+pad)
    axis.set_ylim(2.48, -.55)
    axis.set_yticks(range(3), [NAMES[mode] for mode in ADAPTIVE])
    axis.set_title('B  Adaptive quality vs BP')
    axis.set_xlabel('Paired accuracy difference (percentage points)')
    axis.grid(axis='x', color='#E4E7EA', linewidth=.8)
    axis.text(0, 1.015, 'Positive = higher accuracy than BP', transform=axis.transAxes,
              fontsize=9.5, color='#56616C', va='bottom')
    axis.text(0, -.21, 'Dots: 6 seed differences. Bars: adjusted t intervals.\nDotted line: -2 pp quality margin.',
              transform=axis.transAxes, fontsize=9.5, color='#56616C', va='top')

    # C: each frozen state stays separate; whiskers are min/max of repeat ratios.
    axis = axes[2]
    axis.axvline(1, color='#202830', linestyle='--', linewidth=1.6)
    maximum = 1.
    offsets = (-.21, 0., .21)
    for state_index, state_key in enumerate(STATES):
        for mode_index, mode in enumerate(ADAPTIVE):
            values = ratios[state_key, mode]
            median, low, high = float(np.median(values)), float(values.min()), float(values.max())
            maximum = max(maximum, high)
            axis.errorbar(median, state_index + offsets[mode_index],
                          xerr=[[median-low], [high-median]], fmt='o',
                          color=COLORS[mode], markersize=5.5, elinewidth=1.6,
                          capsize=3.5, label=NAMES[mode] if state_index == 0 else None)
    axis.set_xlim(0, maximum * 1.09)
    axis.set_ylim(3.58, -.58)
    axis.set_yticks(range(4), ['Memory: initial', 'Memory: step 1,800',
                              'Mod4: initial', 'Mod4: step 1,800'])
    axis.set_title('C  Frozen-gradient time vs BP')
    axis.set_xlabel('Paired wall-time ratio (candidate / BP)')
    axis.grid(axis='x', color='#E4E7EA', linewidth=.8)
    axis.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=3, fontsize=9,
                frameon=False, columnspacing=1.0, handletextpad=.4)
    axis.text(0, 1.015, 'Lower = faster; dashed line = BP', transform=axis.transAxes,
              fontsize=9.5, color='#56616C', va='bottom')

    # Keep panel headings clear of the short interpretation captions.
    for axis in axes:
        axis.set_title(axis.get_title(), y=1.12)

    cpu = timing['cpu'].split(':', 1)[-1].strip()
    footer = [
        'A/B: 512 shared OOD validation examples per seed. B uses three prespecified paired comparisons and Bonferroni-adjusted intervals (familywise 95%).',
        'C: median and min-max of 7 paired repeat ratios; each ratio uses means of 5 gradient calls. Two warmups per mode/state are excluded. States are not pooled.',
        f'Hardware: {cpu}; CPU quota: {timing["cpu_quota"]}; 1 thread; FP32 math SDPA; batch 16. CPU clock is not fixed or measured.',
        'Timing whiskers show repeat variation, not confidence intervals. These are frozen-gradient measurements, not end-to-end training speed or GPU throughput.'
    ]
    y = .165
    for line in footer:
        wrapped = textwrap.fill(line, width=178)
        fig.text(.055, y, wrapped, fontsize=9.5, color='#4C5864', va='top', linespacing=1.35)
        y -= .033 * (wrapped.count('\n') + 1)
    hashes = {name: sha(ROOT / name) for name in ('summary.json', 'timing.json', 'protocol.json', 'plot_results.py')}
    provenance = '; '.join(f'{name} sha256={digest}' for name, digest in hashes.items())
    fig.savefig(output_png, dpi=200, bbox_inches='tight', metadata={'Title': 'Adaptive residual-path depth',
                                                                 'Description': provenance})
    fig.savefig(output_pdf, bbox_inches='tight', metadata={'Title': 'Adaptive residual-path depth: quality and compute',
                                                         'Subject': provenance,
                                                         'Keywords': 'paired seeds; Bonferroni; frozen gradient timing; exploratory'})
    plt.close(fig)
    print(json.dumps({'created': [str(output_png), str(output_pdf)], 'source_hashes': hashes,
                      'output_sha256': {p.name: sha(p) for p in (output_png, output_pdf)}}, indent=2))


if __name__ == '__main__':
    main()
