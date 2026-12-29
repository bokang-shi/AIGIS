"""Build the F5 held-protein evidence figure from five aggregate rows.

Use Python 3.11+ with Matplotlib. Running this file produces vector PDF and SVG
alongside the source, or pass --out DIRECTORY [--png] for a separate proof.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BASE = Path(__file__).resolve().parent
NAME = 'F5_protein_evidence'
TITLE = 'Contribution of protein matches to BioSNAP held-protein discrimination'
DESCRIPTION = ('The aligned model reaches 0.9310 pooled AUROC and 0.8729 within-ligand '
               'ordering, compared with 0.8473 and 0.7208 under matched-frequency '
               'reassignment. A follow-up list of 1,629 pairs contains 43 sampled '
               'non-reports with aligned evidence and 225 under reassignment.')
INK = '#132736'
MUTED = '#405568'
LINE = '#DBE2E6'
BLUE = '#00679C'
ORANGE = '#A64C0B'
GREEN = '#006B55'
GREY = '#526576'
RAMP = LinearSegmentedColormap.from_list('agreement', ['#F2F6F7', '#B6D7DD', '#4F8DA3', '#13465F'])
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.0,
    'text.color': INK,
    'xtick.color': MUTED,
    'ytick.color': INK,
    'axes.unicode_minus': True,
    'axes.edgecolor': '#899BAB',
    'axes.linewidth': .62,
    'pdf.fonttype': 42,
    'svg.fonttype': 'path',
    'svg.hashsalt': 'F5_ALIGNED_2026',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})


def inputs():
    data = (BASE / 'plot_data.tsv').read_text(encoding='utf-8')
    card = json.loads((BASE / 'sources.json').read_text(encoding='utf-8'))
    if sha256(data.encode('utf-8')).hexdigest() != card['table_sha256']:
        raise ValueError('Aggregate readings differ from the recorded source.')
    rows = list(csv.DictReader(StringIO(data), delimiter='\t'))
    assert [row['code'] for row in rows] == ['chemical', 'rotated', 'direct', 'distinct', 'aligned']
    assert card['reports'] + card['sampled'] == 5340
    for row in rows[:-1]:
        for field in ('auc', 'drug_macro'):
            delta = float(rows[-1][field]) - float(row[field])
            assert abs(delta - float(row[field + '_delta'])) < 1e-12
            assert float(row[field + '_lo']) < delta < float(row[field + '_hi'])
    return rows


def head(fig, x, y, letter, title):
    fig.text(x, y, letter, va='baseline', fontsize=11.4, weight='bold')
    fig.text(x + .035, y, title, va='baseline', fontsize=9.3, weight='bold')


def tone(value):
    level = min(1., max(0., (value - .5) / .45))
    rgba = RAMP(level)
    def luminance(t):
        return t / 12.92 if t <= .04045 else ((t + .055) / 1.055) ** 2.4
    y = sum(a * luminance(b) for a, b in zip((.2126, .7152, .0722), rgba[:3]))
    return rgba, 'white' if y < .179 else '#061623'


def table(fig, rows):
    head(fig, .018, .952, 'A', 'Which protein matches carry information?')
    fig.text(.053, .909, 'All models use the same ligand history. Darker cells indicate higher scores.',
             color=MUTED, fontsize=8.0)
    grid = fig.add_axes([.018, .509, .966, .372])
    grid.set_xlim(0, 1)
    grid.set_ylim(5.5, -.5)
    grid.axis('off')
    left = .294
    width = (1 - left) / 4
    grid.text(.006, 0, 'Protein evidence', va='center', fontsize=8, weight='bold')
    fields = [('auc', 'Pooled AUROC'), ('ap', 'Average precision'),
              ('drug_macro', 'Within ligand'), ('protein_macro', 'Within protein')]
    for j, (_, label) in enumerate(fields):
        grid.text(left + (j + .5) * width, 0, label, ha='center', va='center', fontsize=7.7, weight='bold')
    for i, row in enumerate(rows, 1):
        weight = 'bold' if i == 5 else 'normal'
        grid.text(.006, i, row['display'], va='center', fontsize=8.05, weight=weight)
        grid.plot([.004, left - .012], [i - .5, i - .5], color=LINE, lw=.65)
        for j, (key, _) in enumerate(fields):
            val = float(row[key])
            colour, text = tone(val)
            grid.add_patch(plt.Rectangle((left + j * width, i - .5), width, 1, lw=1.2,
                                          facecolor=colour, edgecolor='white'))
            grid.text(left + (j + .5) * width, i, f'{val:.3f}', ha='center', va='center',
                      color=text, fontsize=8.5, weight=weight)


def axis(fig, pos, labels):
    ax = fig.add_axes(pos)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.tick_params(axis='y', length=0, labelsize=7.6, pad=4)
    ax.tick_params(axis='x', labelsize=7.5, width=.6, length=2.8, pad=2.5)
    for j in range(1, len(labels)):
        ax.axhline(j - .5, color=LINE, lw=.52, zorder=0)
    return ax


def effects(fig, rows):
    head(fig, .018, .450, 'B', 'Gain from both aligned sources')
    ax = axis(fig, [.212, .106, .351, .245],
              ['vs history only', 'vs reassignment', 'vs same ligand', 'vs other ligands'])
    ax.set_xlim(-1, 41.4)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.axvline(0, color=GREY, lw=.7, dashes=(2, 2), zorder=1)
    for field, label, y, color, symbol in (
        ('auc', 'AUROC', -.153, BLUE, 'o'),
        ('drug_macro', 'Within ligand', .153, ORANGE, '^'),
    ):
        for i, row in enumerate(rows[:-1]):
            lo, mid, hi = [100 * float(row[field + '_' + k]) for k in ('lo', 'delta', 'hi')]
            ax.plot([lo, hi], [i + y] * 2, lw=1.28, color=color, zorder=2)
            ax.plot([lo, hi], [i + y] * 2, '|', ms=4.7, mew=.87, color=color, zorder=2)
            ax.plot(mid, i + y, marker=symbol, ms=5.1, color=color, mec='white', mew=.42,
                    linestyle='none', zorder=3, label=label if i == 0 else None)
    ax.legend(loc='center left', bbox_to_anchor=(-.46, 1.187), ncol=2, frameon=False,
              columnspacing=1.7, handletextpad=.3, fontsize=7.7, handlelength=1)
    ax.set_xlabel('Percentage points with 95% intervals', fontsize=7.8, color=MUTED, labelpad=4.5)


def yield_panel(fig, rows):
    head(fig, .615, .450, 'C', '1,629 follow-ups per model')
    fig.text(.650, .402, 'Sampled non-reports. Fewer is better.', color=MUTED, fontsize=7.65)
    ax = axis(fig, [.767, .106, .210, .245], ['History only', 'Reassigned', 'Aligned'])
    ax.set_xlim(0, 500)
    ax.set_xticks([0, 100, 200, 300, 400])
    for k, row in enumerate([r for r in rows if r['sampled']]):
        value = int(row['sampled'])
        assert int(row['reports']) + value == int(row['calls']) == 1629
        ax.barh(k, value, height=.49, color=[GREY, BLUE, GREEN][k])
        ax.text(value + 14, k, f'{value}', va='center', fontsize=8.0, weight='bold')
    ax.set_xlabel('Sampled pairs', fontsize=7.8, color=MUTED, labelpad=4.5)


def draw(rows, output, raster):
    fig = plt.figure(figsize=(183 / 25.4, 122 / 25.4))
    table(fig, rows)
    effects(fig, rows)
    yield_panel(fig, rows)
    output.mkdir(exist_ok=True, parents=True)
    fig.savefig(output / (NAME + '.pdf'), metadata=dict(
        Title=TITLE, Subject=DESCRIPTION, Creator='AIGIS research', CreationDate=None, ModDate=None))
    fig.savefig(output / (NAME + '.svg'), metadata=dict(
        Title=TITLE, Description=DESCRIPTION, Creator='AIGIS research', Date=None))
    if raster:
        fig.savefig(output / (NAME + '.png'), dpi=225)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=TITLE)
    parser.add_argument('--out', type=Path, default=BASE)
    parser.add_argument('--png', action='store_true')
    args = parser.parse_args()
    draw(inputs(), args.out, args.png)
