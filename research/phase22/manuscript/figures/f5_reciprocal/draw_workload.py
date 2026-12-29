"""Draw the held-protein workload and exposure analysis as print-ready vectors."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
STEM = 'F5_reciprocal_workload'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET = '#142D41', '#41586C'
GRID, ZERO, AREA = '#DCE5EB', '#8495A5', '#CBE6E1'
ART = {'Komet': (NAVY, 'D'), 'support': (TEAL, 'o'), 'tail': (OCHRE, 's')}
NAME = {'Komet': 'Komet', 'support': 'Support', 'tail': 'Tail'}
mpl.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 8,
        'axes.unicode_minus': True,
        'axes.edgecolor': ZERO,
        'axes.linewidth': 0.6,
        'text.color': INK,
        'xtick.color': QUIET,
        'ytick.color': INK,
        'pdf.fonttype': 42,
        'svg.fonttype': 'path',
        'svg.hashsalt': 'f5-biosnap-opportunity-1229',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    }
)


def header(fig, x, y, letter, title, note):
    fig.text(x, y, letter, color=TEAL, fontweight='bold', size=11)
    fig.text(x + 0.032, y, title, color=NAVY, fontweight='bold', size=9.45)
    fig.text(x, y - 0.034, note, color=QUIET, size=7.7)


def axes(fig, rect, horizontal=False):
    p = fig.add_axes(rect)
    p.set_axisbelow(True)
    p.grid(axis='x' if horizontal else 'y', lw=0.6, color=GRID)
    p.spines[['right', 'top']].set_visible(False)
    p.tick_params(axis='both', length=2.7, pad=3.2, labelsize=7.8, color=ZERO, width=0.6)
    if horizontal:
        p.spines['left'].set_visible(False)
        p.tick_params(axis='y', length=0, pad=4.5)
    return p


def key(a, profiles, where='lower left'):
    entries = [
        Line2D(
            [0],
            [0],
            marker=ART[k][1],
            color=ART[k][0],
            mfc=ART[k][0],
            mec='white',
            ls='none',
            ms=6.3,
            mew=0.6,
            label=NAME[k],
        )
        for k in profiles
    ]
    a.legend(
        handles=entries,
        loc=where,
        frameon=False,
        handletextpad=0.32,
        handlelength=0.8,
        borderaxespad=0.1,
        columnspacing=1,
        labelcolor=INK,
        fontsize=7.7,
    )


def u(x, pos=None):
    return f'{int(x):,}'


def dot(ax, x, y, key, size=6.0):
    color, shape = ART[key]
    ax.plot(x, y, marker=shape, ms=size, mfc=color, mec='white', mew=0.7, color=color, ls='none', zorder=4)


def matched(fig, rows, operating):
    p = axes(fig, [0.080, 0.635, 0.387, 0.244])
    p.set(xlim=(0, 5360), ylim=(0.49, 1.022), xticks=range(0, 5001, 1000), yticks=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    p.xaxis.set_major_formatter(FuncFormatter(u))
    p.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x * 100:.0f}%'))
    p.set_xlabel('Pairs called', labelpad=3.5, color=QUIET)
    for model, style in [('Komet', '--'), ('support', '-')]:
        color = ART[model][0]
        p.plot([r['n'] for r in rows], [r['precision'][model] for r in rows], ls=style, lw=1.55, color=color)
        point = operating[model]
        dot(p, point['n'], point['precision'], model, 6.6)
    key(p, ['support', 'Komet'])
    fig.text(0.080, 0.544, 'Markers show each validation MCC rule.', fontsize=7.55, color=QUIET)


def gains(fig, rows):
    p = axes(fig, [0.564, 0.635, 0.397, 0.244])
    x = [r['n'] for r in rows]
    y = [r['difference'] for r in rows]
    low = [r['low'] for r in rows]
    high = [r['high'] for r in rows]
    p.set(xlim=(0, 5360), ylim=(-25, 260), xticks=range(0, 5001, 1000), yticks=(0, 50, 100, 150, 200, 250))
    p.xaxis.set_major_formatter(FuncFormatter(u))
    p.axhline(0, color=ZERO, lw=0.8)
    p.fill_between(x, low, high, color=AREA, lw=0)
    p.plot(x, y, color=TEAL, lw=1.6)
    for item in rows:
        if item['n'] in (1629, 1842, 2338):
            dot(p, item['n'], item['difference'], 'support', 5.3)
    p.set_xlabel('Pairs called', labelpad=3.5, color=QUIET)
    fig.text(0.564, 0.544, 'Shading shows pointwise 95% intervals.', fontsize=7.55, color=QUIET)


def fixed(fig, rows):
    p = axes(fig, [0.088, 0.154, 0.311, 0.247], True)
    p.set(xlim=(-10, 209), ylim=(5.58, -0.58), xticks=(0, 50, 100, 150, 200), yticks=(0.5, 2.5, 4.5))
    p.set_yticklabels(['1,629', '1,842', '2,338'])
    p.axvline(0, color=ZERO, lw=0.9)
    for i in (1.5, 3.5):
        p.axhline(i, lw=0.55, color=GRID)
    for row, j in zip(rows, range(6), strict=True):
        color = ART[row['method']][0]
        x = row['difference']
        p.plot([row['low'], row['high']], [j, j], color=color, lw=1.45, solid_capstyle='round')
        dot(p, x, j, row['method'])
        p.text(
            1.04,
            j,
            f'+{x:.0f}',
            color=color,
            fontsize=7.9,
            fontweight='bold',
            va='center',
            ha='left',
            transform=p.get_yaxis_transform(),
        )
    p.set_xlabel('Additional reports over Komet', color=QUIET, labelpad=4)
    for x, label in ((0.104, 'support'), (0.288, 'tail')):
        fig.add_artist(
            Line2D(
                [x], [0.063], marker=ART[label][1], color=ART[label][0], ls='none', ms=5.4, transform=fig.transFigure
            )
        )
        fig.text(x + 0.014, 0.063, NAME[label], ha='left', va='center', color=INK, size=7.8)


def cold(fig, values):
    p = axes(fig, [0.643, 0.154, 0.258, 0.247], True)
    p.set(xlim=(0, 36), ylim=(8.7, -0.7), xticks=(0, 10, 20, 30), yticks=(1, 4, 7))
    p.set_yticklabels(['Global 1,629', 'Local 30', 'By MCC'])
    p.tick_params(axis='y', pad=6.0)
    for i in (2.5, 5.5):
        p.axhline(i, lw=0.55, color=GRID)
    for y, stage in enumerate(('overall', 'local', 'threshold')):
        for j, actor in enumerate(('Komet', 'support', 'tail')):
            item = values[actor][stage]
            color = ART[actor][0]
            row = 3 * y + j
            p.barh(row, item['h'], height=0.58, color=color, edgecolor='none')
            p.text(
                1.02,
                row,
                f'{item["h"]}/{item["n"]}',
                ha='left',
                va='center',
                color=color,
                transform=p.get_yaxis_transform(),
                size=7.4,
            )
    p.set_xlabel('Reports recovered', color=QUIET, labelpad=4)
    fig.text(0.536, 0.055, 'Komet, Support, Tail    •    Reports / calls', fontsize=7.45, color=QUIET)


def draw(data, output):
    output.mkdir(exist_ok=True, parents=True)
    assert len(data['curves']) == 23 and len(data['fixed']) == 6
    assert [round(x['difference']) for x in data['fixed']] == [40, 44, 69, 73, 150, 151]
    fig = plt.figure(figsize=(178 / 25.4, 151 / 25.4))
    header(fig, 0.017, 0.959, 'A', 'Precision at matched workloads', 'BioSNAP   ·   5,340 held-protein pairs')
    header(fig, 0.528, 0.959, 'B', 'Reports gained at the same cost', 'AIGIS Support minus historical Komet')
    header(fig, 0.017, 0.471, 'C', 'Three prespecified budgets', 'Paired changes and 95% intervals')
    header(fig, 0.528, 0.471, 'D', 'Unfamiliar molecules', '99 pairs   ·   60 reports   ·   66 held proteins')
    matched(fig, data['curves'], data['observed'])
    gains(fig, data['curves'])
    fixed(fig, data['fixed'])
    cold(fig, data['cold'])
    fig.text(
        0.017,
        0.010,
        'Development only   •   436 proteins   •   2,882 molecular groups   •   4,096 paired crossed bootstrap draws',
        fontsize=7.45,
        color=QUIET,
    )
    pdfmeta = dict(
        Title=data['title'], Subject=data['description'], Creator='AIGIS research', CreationDate=None, ModDate=None
    )
    fig.savefig(output / (STEM + '.pdf'), metadata=pdfmeta)
    file = output / (STEM + '.svg')
    fig.savefig(
        file, metadata=dict(Title=data['title'], Description=data['description'], Creator='AIGIS research', Date=None)
    )
    file.write_text(
        '\n'.join(s.rstrip() for s in file.read_text(encoding='utf8').splitlines()) + '\n',
        encoding='utf8',
        newline='\n',
    )
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE / 'workload.json')
    parser.add_argument('--out', type=Path, default=HERE)
    cfg = parser.parse_args()
    draw(json.loads(cfg.data.read_bytes()), cfg.out)
