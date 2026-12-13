from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

OUT = Path(__file__).resolve().parent
D = json.loads((OUT / 'analysis.json').read_text())
M = json.loads((OUT / 'development_metrics.json').read_text())
A = json.loads((OUT / 'All_analysis.json').read_text())
C = {'e4b': '#506c9c', 'ebf': '#cf8b25', 'ec1': '#12877d'}
LABEL = {'e4b': 'e4b: RL150', 'ebf': 'e4bF: final SFT', 'ec1': 'ec1: periodic EC'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.labelsize': 11, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': '#b7c0ca', 'text.color': '#223143',
    'axes.labelcolor': '#223143', 'xtick.color': '#46566b', 'ytick.color': '#46566b',
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#e7ebef', lw=.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=165)
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


def panels(title, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.3))
    fig.subplots_adjust(left=.085, right=.975, top=.84, bottom=.13, hspace=.46, wspace=.28)
    fig.suptitle(title, x=.085, y=.975, ha='left', fontsize=20, weight='bold')
    fig.text(.085, .932, subtitle, fontsize=11)
    return fig, axes


fig, axes = panels('e4bF complete: final SFT helps; periodic EC remains ahead',
    'Development suite: 137 RL-unseen + 138 RL-trained tasks × 8 trials. Benchmark family weighting.')
fig.text(.085, .900, 'Unseen paired gains: e4bF − e4b +4.33 [1.10, 7.53] pp; ec1 − e4bF +3.28 [0.79, 5.70] pp.',
         color='#59697c', fontsize=10)
ax = axes[0, 0]
width = .23
for i, m in enumerate(C):
    values = [100 * M['models'][m][s]['benchmark_weighted']['ASR'] for s in ['unseen', 'trained']]
    bars = ax.bar(np.arange(2) + (i - 1) * width, values, width, color=C[m], label=D['labels'][m])
    ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=10)
ax.set(ylim=(0, 100), xticks=[0, 1], xticklabels=['RL-unseen', 'RL-trained'], ylabel='Weighted success rate (%)')
ax.set_title('A   Final model success rates', loc='left', pad=14)
ax.legend(frameon=False, ncol=3, loc='upper left')
grid(ax)

for ax, split, panel in [(axes[0, 1], 'unseen', 'B'), (axes[1, 1], 'trained', 'D')]:
    for m in C:
        ax.plot(range(601), 100 * np.array(D['development_curves'][m][split]), color=C[m], lw=2, label=D['labels'][m])
    ax.set(xlim=(0, 600), ylim=(0, 85), xticks=range(0, 601, 100),
           xlabel='Environment action budget', ylabel='Success within budget (%)')
    ax.set_title(f'{panel}   RL-{split} budget curves', loc='left', pad=14)
    ax.legend(frameon=False, loc='lower right')
    grid(ax)

ax = axes[1, 0]
families = ['craft3x3', 'craft2x2', 'mine', 'kill', 'smelt']
for offset, key, label, color in [(-.14, 'ebf_minus_e4b', 'e4bF − e4b', C['ebf']),
                                 (.14, 'ec1_minus_ebf', 'ec1 − e4bF', C['ec1'])]:
    for i, f in enumerate(families):
        r = D['development_comparisons'][key]['unseen']['families'][f]
        point = 100 * (r['b'] - r['a'])
        low, high = 100 * np.array(r['ci95'])
        ax.errorbar(point, i + offset, xerr=[[point - low], [high - point]], fmt='o',
                    color=color, lw=1.6, capsize=3, ms=5, label=label if i == 0 else None)
ax.axvline(0, ls='--', color='#8994a2', lw=1)
ax.set(xlim=(-15, 43), ylim=(4.65, -.7), yticks=range(5),
       yticklabels=['Craft 3×3', 'Craft 2×2', 'Collection', 'Combat', 'Smelt'],
       xlabel='Unseen-task gain (percentage points; 95% interval)')
ax.set_title('C   Extra EC advantage is clearest in smelting', loc='left', pad=14)
ax.legend(frameon=False, loc='upper right', fontsize=10)
grid(ax, 'x')
fig.text(.085, .058, 'Every model completed 2,392 scheduled slots; 2,200 are scored. No invalid pairs or retries. e4bF is stored under the alias ebf.',
         fontsize=9, color='#59697c')
fig.text(.085, .033, 'Intervals: 10,000 paired task-cluster resamples; category intervals unadjusted. This does not isolate timing from cumulative SFT compute.',
         fontsize=9, color='#59697c')
save(fig, 'e4bF_development')

fig, axes = panels('OpenHA All complete: paired gains reproduce across runs',
    '798 official records / 788 task names × 3 trials; no interact. Primary total: equal mean of three reporting groups.')
fig.text(.085, .900, 'EC two-run mean 70.38% vs RL two-run mean 65.15%: +5.23 pp [3.24, 7.26].', fontsize=11, color='#59697c')
ax = axes[0, 0]
groups = ['collection', 'gui', 'combat']
for i, (name, color) in enumerate([('RL', C['e4b']), ('EC', C['ec1'])]):
    r = A['two_training_runs'][name]
    values = [100 * r[g]['ASR'] for g in groups] + [100 * r['macro_ASR']]
    bars = ax.bar(np.arange(4) + (i - .5) * .36, values, .36, label=name + ' two-run mean', color=color)
    ax.bar_label(bars, fmt='%.2f', fontsize=9, padding=4)
ax.set(ylim=(0, 100), xticks=range(4), xticklabels=['Collection', 'GUI', 'Combat', 'Macro'], ylabel='Success rate (%)')
ax.set_title('A   Main table with both RL baselines', loc='left', pad=14)
ax.legend(frameon=False, loc='upper left', fontsize=9, ncol=2)
grid(ax)

ax = axes[0, 1]
for name, color, label in [('RLmean', C['e4b'], 'RL two-run mean'), ('ECmean', C['ec1'], 'EC two-run mean')]:
    ax.plot(range(601), 100 * np.array(D['All_curves'][name]['macro']), color=color, lw=2.3, label=label)
ax.set(xlim=(0, 600), ylim=(0, 80), xticks=range(0, 601, 100), xlabel='Environment action budget',
       ylabel='Three-group macro success within budget (%)')
ax.set_title('B   Complete All budget curves', loc='left', pad=14)
ax.legend(frameon=False, loc='lower right')
grid(ax)

ax = axes[1, 0]
for i, (key, label, color) in enumerate([('ec0_minus_e4', 'ec0 − e4', '#cf8b25'),
    ('ec1_minus_e4b', 'ec1 − e4b', C['ec1']), ('ECmean_minus_RLmean', 'Paired two-run mean', C['e4b'])]):
    r = D['All_comparisons'][key]['all']['macro']
    value = 100 * r['difference']; low, high = 100 * np.array(r['ci95'])
    ax.errorbar(value, i, xerr=[[value-low], [high-value]], fmt='o', color=color, lw=2, capsize=4, ms=7)
    ax.text(10.2, i, f'{value:+.2f}', ha='right', va='center', color=color, fontsize=11)
ax.axvline(0, color='#8994a2', lw=1)
ax.set(xlim=(-.5, 10.7), ylim=(2.65, -.65), yticks=range(3),
       yticklabels=['ec0 − e4', 'ec1 − e4b', 'Two-run mean'], xlabel='Macro gain (percentage points; 95% interval)')
ax.set_title('C   Individual paired gains: +5.12 and +5.34 pp', loc='left', pad=14)
grid(ax, 'x')

ax = axes[1, 1]
for i, group in enumerate(groups):
    r = D['All_comparisons']['ECmean_minus_RLmean']['all']['groups'][group]
    value = 100 * r['difference']; low, high = 100 * np.array(r['ci95'])
    ax.errorbar(value, i, xerr=[[value-low], [high-value]], fmt='o', color=C['ec1'], lw=2, capsize=4, ms=7)
    ax.text(13.7, i, f'{value:+.2f}', ha='right', va='center', color=C['ec1'], fontsize=11)
ax.axvline(0, ls='--', color='#8994a2', lw=1)
ax.set(xlim=(-3, 14.3), ylim=(2.65, -.65), yticks=range(3), yticklabels=['Collection', 'GUI', 'Combat'],
       xlabel='Two-run mean gain (percentage points; 95% interval)')
ax.set_title('D   GUI/combat gains; collection uncertain', loc='left', pad=14)
grid(ax, 'x')
fig.text(.085, .058, 'e4b All: 2,394 slots, zero invalid/retried episodes. One historical GROW-invalid slot is removed from every model: 2,393 retained each.',
         fontsize=9, color='#59697c')
fig.text(.085, .033, 'Task-name cluster bootstrap preserves duplicate official records. Intervals quantify task uncertainty, not training-run variance. e4bF All was not run.',
         fontsize=9, color='#59697c')
save(fig, 'All_two_run_results')
print('Saved e4bF_development and All_two_run_results (PNG/PDF).')
