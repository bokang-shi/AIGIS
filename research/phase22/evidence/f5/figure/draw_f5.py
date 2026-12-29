"""Reproduce the two-column F5 manuscript figure from signed aggregate rows.

Python 3.11 with Matplotlib 3.11.2 was used for the reference render. Run
python draw_f5.py to create the vector PDF and SVG beside the source, or use
python draw_f5.py --out figure --png for a separate preview and both vectors.
"""
from pathlib import Path
from argparse import ArgumentParser
import csv
import hashlib
import json
import math

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE = Path(__file__).resolve().parent
STYLE = {
    'base': ('#263443', 's'),
    'prior': ('#657083', 'D'),
    'support': ('#00649D', 'o'),
    'control': ('#657083', 'x'),
    'available': ('#00755C', 'o'),
    'matched': ('#A54810', '^'),
}
TEXT = '#192939'
QUIET = '#40536A'
LINE = '#DCE2E8'
TITLE = 'BioSNAP held-protein prediction on the original ConPLex split'
ALT = ('Among 1,629 follow-ups the support average selects 35 sampled non-reports '
       'and Komet selects 89. The lower panels show precision and recall differences '
       'at separate validation-selected cutoffs. Exact values are in plot_data.tsv.')
NAME = 'F5_held_protein'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.0,
    'axes.unicode_minus': True,
    'axes.edgecolor': '#8C9BAA',
    'axes.linewidth': .65,
    'text.color': TEXT,
    'xtick.color': QUIET,
    'ytick.color': TEXT,
    'pdf.fonttype': 42,
    'svg.fonttype': 'path',
    'svg.hashsalt': 'AIGIS-F5-2026',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

def inputs():
    file = BASE / 'plot_data.tsv'
    meta = json.loads((BASE / 'sources.json').read_text(encoding='utf-8'))
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('The aggregate data file does not match its receipt')
    with file.open(encoding='utf-8', newline='') as stream:
        values = list(csv.DictReader(stream, delimiter='\t'))
    blocks = {key: [r for r in values if r['metric'] == key]
              for key in ('mean_recall', 'precision', 'recall')}
    assert len(blocks['mean_recall']) == 5 and len(blocks['precision']) == 7
    assert [r['method'] for r in blocks['precision']] == [r['method'] for r in blocks['recall']]
    for row in values:
        assert int(row['scored']) == 5340
        assert int(row['reports']) + int(row['sampled']) == int(row['calls'])
        assert abs(float(row['value']) - float(row['komet']) - float(row['delta'])) < 1e-10
        assert float(row['lo']) <= float(row['delta']) <= float(row['hi'])
    return blocks

def number(value, pos):
    if abs(value) < 1e-8:
        return '0'
    return ('+' if value > 0 else '−') + f'{abs(value):g}'

def base_axis(figure, bounds, data, show_names):
    ax = figure.add_axes(bounds)
    count = len(data)
    ax.set_ylim(count - .5, -.5)
    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0, pad=5, labelsize=7.7)
    ax.tick_params(axis='x', length=2.6, width=.65, pad=3, labelsize=7.4)
    ax.set_yticks(range(count), labels=[r['display'] if show_names else '' for r in data])
    for i in range(1, count):
        ax.axhline(i - .5, color=LINE, lw=.44, zorder=0)
    return ax

def header(figure, x, y, letter, name):
    figure.text(x, y, letter, fontsize=11.5, weight='bold', va='baseline')
    figure.text(x + .035, y, name, fontsize=9.2, weight='bold', va='baseline')

def forest(ax, data, label):
    low = min(0, min(100 * float(x['lo']) for x in data))
    high = max(0, max(100 * float(x['hi']) for x in data))
    step = next(v for v in (1, 2, 2.5, 5, 10, 15, 20, 25) if (high-low)/v <= 5.65)
    lower = min(-.14 * step, step * math.floor(low/step) - .14 * step)
    upper = max(.14 * step, step * math.ceil(high/step) + .14 * step)
    ticks = [i * step for i in range(math.ceil(lower/step), math.floor(upper/step) + 1)]
    ax.set_xlim(lower, upper)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    ax.axvline(0, color='#657486', lw=.78, dashes=(2.6, 2.1), zorder=1)
    for i, row in enumerate(data):
        c, symbol = STYLE[row['group']]
        lo, center, hi = [100 * float(row[k]) for k in ('lo', 'delta', 'hi')]
        if hi > lo:
            ax.plot([lo, hi], [i, i], color=c, lw=1.35, zorder=2, solid_capstyle='round')
            ax.plot([lo, hi], [i, i], '|', color=c, ms=4.6, mew=.9, zorder=2)
        ax.plot(center, i, marker=symbol, ms=5.5 if symbol != 'x' else 5.0,
                color=c, mec='white' if symbol != 'x' else c,
                mew=.53 if symbol != 'x' else 1.28, linestyle='none', zorder=3)
    ax.set_xlabel(label, fontsize=7.8, labelpad=4, color=QUIET)

def draw(data, output, raster):
    output.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(183 / 25.4, 140 / 25.4))
    left, right, width = .214, .622, .343
    rank = data['mean_recall']
    precision, recall = data['precision'], data['recall']
    a = base_axis(figure, [left, .613, width, .272], rank, True)
    b = base_axis(figure, [right, .613, width, .272], rank, False)
    c = base_axis(figure, [left, .108, width, .312], precision, True)
    d = base_axis(figure, [right, .108, width, .312], recall, False)
    header(figure, .020, .954, 'A', 'Sampled non-reports in 1,629 calls')
    header(figure, .584, .954, 'B', 'Early ranking against Komet')
    figure.text(.055, .911, 'All lists have the same size. Fewer sampled pairs are better.',
                fontsize=7.7, color=QUIET)
    figure.text(.619, .911, 'Mean recall over the first 5% of non-reports.',
                fontsize=7.7, color=QUIET)
    a.set_xlim(0, 104)
    a.set_xticks((0, 20, 40, 60, 80, 100))
    for i, row in enumerate(rank):
        value = int(row['sampled'])
        a.barh(i, value, height=.50, color=STYLE[row['group']][0], zorder=2)
        a.text(value + 2.6, i, str(value), va='center', fontsize=8.1, weight='bold')
    a.set_xlabel('Number of sampled pairs', fontsize=7.8, labelpad=4, color=QUIET)
    forest(b, rank, 'Difference in percentage points')
    header(figure, .020, .481, 'C', 'Precision at the validation cutoff')
    header(figure, .584, .481, 'D', 'Recall at the validation cutoff')
    pp = 100 * float(precision[0]['komet'])
    rr = 100 * float(recall[0]['komet'])
    figure.text(.055, .442, f'Each model maximises validation MCC. Komet precision is {pp:.2f}%.',
                color=QUIET, fontsize=7.7)
    figure.text(.619, .442, f'Komet recall is {rr:.2f}% on 2,578 reports.', color=QUIET, fontsize=7.7)
    forest(c, precision, 'Percentage points versus Komet')
    forest(d, recall, 'Percentage points versus Komet')
    pdf_meta = {'Title': TITLE, 'Subject': ALT, 'Creator': 'AIGIS research',
                'CreationDate': None, 'ModDate': None}
    svg_meta = {'Title': TITLE, 'Description': ALT, 'Creator': 'AIGIS research', 'Date': None}
    figure.savefig(output / (NAME + '.pdf'), metadata=pdf_meta)
    figure.savefig(output / (NAME + '.svg'), metadata=svg_meta)
    if raster:
        figure.savefig(output / (NAME + '.png'), dpi=250)
    plt.close(figure)

if __name__ == '__main__':
    parser = ArgumentParser(description=TITLE)
    parser.add_argument('--out', type=Path, default=BASE)
    parser.add_argument('--png', action='store_true')
    opts = parser.parse_args()
    draw(inputs(), opts.out, opts.png)
