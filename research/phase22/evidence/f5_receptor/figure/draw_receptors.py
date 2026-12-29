"""Redraw the F5 receptor support study from signed aggregate data only."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json

import matplotlib as mpl

mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
BASENAME = 'F5_receptor_support'
TITLE = 'Receptor support and ranking on the BioSNAP unseen-protein panel'
TEXT = '#192939'
QUIET = '#40536A'
GRID = '#DFE6EC'
ZERO = '#8996A6'
ACCENT = '#00649D'
FAMILIES = {
    'apart': ('Apart', '#00735B', 'o'),
    'random': ('Random', '#00649D', 's'),
    'together': ('Together', '#A44912', '^'),
}
mpl.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 8.0,
        'axes.unicode_minus': True,
        'axes.edgecolor': ZERO,
        'axes.linewidth': 0.65,
        'text.color': TEXT,
        'xtick.color': QUIET,
        'ytick.color': TEXT,
        'pdf.fonttype': 42,
        'svg.fonttype': 'path',
        'svg.hashsalt': 'AIGIS-F5-2026-receptors',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    }
)


def inputs():
    raw = HERE / 'aggregates.tsv'
    doc = json.loads((HERE / 'sources.json').read_bytes())
    if hashlib.sha256(raw.read_bytes()).hexdigest() != doc['data']:
        raise ValueError('Unexpected aggregate digest')
    with raw.open(encoding='utf8', newline='') as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    panels = {letter: [r for r in rows if r['panel'] == letter] for letter in 'ABCD'}
    assert [len(v) for v in panels.values()] == [3, 4, 15, 3]
    assert sum(int(r['n']) for r in panels['B'][1:]) == 5340
    for row in panels['B']:
        assert float(row['low']) <= float(row['y']) <= float(row['high'])
    for row in panels['D']:
        assert float(row['low']) <= float(row['x']) <= float(row['high'])
    return panels, doc['description']


def signed(x, pos):
    return '0' if abs(x) < 1e-10 else ('+' if x > 0 else '−') + f'{abs(x):g}'


def header(fig, x, y, label, title, note):
    fig.text(x, y, label, fontsize=10.3, fontweight='bold', va='top', color=TEXT)
    fig.text(x + 0.035, y, title, fontsize=9.7, fontweight='bold', va='top', color=TEXT)
    fig.text(x + 0.035, y - 0.049, note, fontsize=7.6, va='top', color=QUIET)


def base(fig, bounds, horizontal=True):
    ax = fig.add_axes(bounds)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='both', length=3, width=0.65, labelsize=7.7, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis='x' if horizontal else 'y', lw=0.62, color=GRID)
    if horizontal:
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    return ax


def intervals(ax, table, shuffle):
    ax.axvline(0, color=ZERO, lw=0.85, zorder=0)
    for i, row in enumerate(table):
        mid = 100 * float(row['y'])
        x0 = 100 * float(row['x'])
        left = 100 * float(row['low'])
        right = 100 * float(row['high'])
        color = FAMILIES[row['family']][1] if shuffle else ACCENT
        shape = FAMILIES[row['family']][2] if shuffle else 'o'
        if shuffle:
            ax.plot([left, right], [i, i], lw=2.8, color='#ADBCC8', solid_capstyle='butt')
            ax.plot(x0, i, marker='|', markersize=7.4, markeredgewidth=1.0, color=QUIET)
        else:
            ax.plot([left, right], [i, i], lw=1.05, color=color)
            ax.plot([left, right], [i, i], ls='none', marker='|', markersize=5.4, color=color, markeredgewidth=0.82)
        ax.plot(mid, i, marker=shape, lw=0, color=color, ms=5.0, markeredgewidth=0.5, markeredgecolor='white')
        ax.text(
            1.015,
            i,
            f'{mid:+.2f}'.replace('-', '−'),
            transform=ax.get_yaxis_transform(),
            va='center',
            fontsize=7.7,
            fontweight='bold',
            color=TEXT,
            ha='left',
        )
    ax.set_yticks(range(len(table)), [r['label'] for r in table])
    ax.set_ylim(len(table) - 0.4, -0.58)
    ax.xaxis.set_major_formatter(FuncFormatter(signed))


def draw(data, alt, dest, raster):
    dest.mkdir(exist_ok=True, parents=True)
    fig = plt.figure(figsize=(183 / 25.4, 138 / 25.4))
    a = base(fig, [0.108, 0.625, 0.355, 0.225])
    b = base(fig, [0.666, 0.625, 0.260, 0.225])
    c = base(fig, [0.108, 0.163, 0.355, 0.220], False)
    d = base(fig, [0.666, 0.163, 0.260, 0.220])
    header(fig, 0.018, 0.978, 'A', 'Matched omissions', 'AUROC before and after averaging assignments.')
    header(
        fig,
        0.519,
        0.978,
        'B',
        'Dependence on receptor affinity',
        'AUROC gain, apart versus together. Paired 95% intervals.',
    )
    header(fig, 0.018, 0.511, 'C', 'Reusing the same five banks', 'Each receptor chooses a bank by retained support.')
    header(fig, 0.519, 0.511, 'D', 'Within-protein ordering', 'Most versus least support. Bars show shuffled choices.')
    for i, row in enumerate(data['A']):
        label, color, symbol = FAMILIES[row['family']]
        start, end = float(row['x']), float(row['y'])
        a.plot([start, end], [i, i], lw=1.5, color=color)
        a.plot(
            start, i, marker=symbol, markersize=5, markeredgewidth=0.9, markerfacecolor='white', markeredgecolor=color
        )
        a.plot(end, i, marker=symbol, markersize=5, markerfacecolor=color, markeredgecolor=color)
        a.text(end + 0.004, i, f'{end:.3f}', ha='left', va='center', fontsize=7.6, color=color, fontweight='bold')
    a.set_xlim(0.85, 0.955)
    a.set_ylim(2.6, -0.58)
    a.set_xticks([0.85, 0.875, 0.90, 0.925, 0.95], ['.850', '.875', '.900', '.925', '.950'])
    a.set_yticks([0, 1, 2], [r['label'] for r in data['A']])
    a.set_xlabel('AUROC', color=QUIET, fontsize=8)
    handles = [
        Line2D(
            [],
            [],
            marker='o',
            linestyle='none',
            markersize=4.5,
            markeredgecolor=QUIET,
            markerfacecolor=face,
            label=text,
        )
        for face, text in [('white', 'Mean of 3 runs'), (QUIET, 'Averaged margins')]
    ]
    a.legend(
        handles=handles,
        frameon=False,
        fontsize=7.25,
        ncols=2,
        loc='lower left',
        bbox_to_anchor=(-0.031, 0.987),
        handlelength=0.9,
        columnspacing=1.2,
        handletextpad=0.3,
        borderpad=0.25,
    )
    intervals(b, data['B'], False)
    b.set_xlim(-2.7, 12.4)
    b.set_xticks([0, 4, 8, 12])
    b.set_xlabel('AUROC difference × 100', color=QUIET, fontsize=8)
    b.axhline(0.5, color=GRID, lw=0.72)
    for kind, (name, color, marker) in FAMILIES.items():
        vals = [r for r in data['C'] if r['family'] == kind]
        c.plot(
            [float(r['x']) for r in vals],
            [float(r['y']) for r in vals],
            color=color,
            lw=1.1,
            marker=marker,
            markersize=4.5,
            markeredgecolor='white',
            markeredgewidth=0.45,
            label=name,
        )
    c.set_xlim(0.75, 5.25)
    c.set_xticks(range(1, 6), ['Most', '2', '3', '4', 'Least'])
    c.set_ylabel('AUROC', fontsize=8, color=QUIET)
    c.set_xlabel('Support retained for the receptor', fontsize=8, color=QUIET)
    c.legend(
        frameon=False,
        fontsize=7.0,
        ncols=3,
        loc='lower left',
        bbox_to_anchor=(-0.03, 0.988),
        handlelength=1.15,
        columnspacing=0.9,
        handletextpad=0.28,
        borderpad=0.2,
    )
    intervals(d, data['D'], True)
    values = [100 * float(x[k]) for x in data['D'] for k in ('y', 'low', 'high')]
    d.set_xlim(min(-1.7, min(values) - 0.55), max(2.0, max(values) + 0.75))
    d.set_xlabel('Concordance difference × 100', fontsize=8, color=QUIET)
    fig.text(
        0.018,
        0.030,
        'BioSNAP held-protein development panel   •   5,340 pairs   •   436 unseen proteins   •   422 with both classes',
        fontsize=7.5,
        color=QUIET,
    )
    meta = {'Title': TITLE, 'Subject': alt, 'Creator': 'AIGIS research', 'CreationDate': None, 'ModDate': None}
    fig.savefig(dest / (BASENAME + '.pdf'), metadata=meta)
    fig.savefig(
        dest / (BASENAME + '.svg'),
        metadata={'Title': TITLE, 'Description': alt, 'Creator': 'AIGIS research', 'Date': None},
    )
    if raster:
        fig.savefig(dest / (BASENAME + '.png'), dpi=210)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=TITLE)
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--png', action='store_true')
    args = parser.parse_args()
    draw(*inputs(), args.out, args.png)
