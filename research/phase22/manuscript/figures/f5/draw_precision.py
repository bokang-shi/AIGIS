"""Render the BioSNAP held-protein decision figure from public aggregates."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
import math
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
STEM = 'F5_precision_and_coverage'
TITLE = 'Ordering, call volume and retained training support on BioSNAP held proteins'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET = '#142D41', '#41586C'
GRID, ZERO = '#DCE5EB', '#8495A5'
STYLE = {'K': (NAVY, 'D'), 'B': (TEAL, 'o'), 'A': (OCHRE, 's'), 'other': (NAVY, 'o'), 'eight': (TEAL, 'D')}
mpl.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 8,
        'axes.unicode_minus': True,
        'axes.edgecolor': ZERO,
        'axes.linewidth': 0.60,
        'text.color': INK,
        'xtick.color': QUIET,
        'ytick.color': INK,
        'pdf.fonttype': 42,
        'svg.fonttype': 'path',
        'svg.hashsalt': 'bio-f5-proteins-1229',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    }
)


def source():
    data = HERE / 'plot.tsv'
    manifest = json.loads((HERE / 'sources.json').read_bytes())
    assert hashlib.sha256(data.read_bytes()).hexdigest() == manifest['sha256']
    with data.open(encoding='utf8', newline='') as h:
        rows = list(csv.DictReader(h, delimiter='\t'))
    sets = {letter: [r for r in rows if r['panel'] == letter] for letter in 'ABCD'}
    assert [len(v) for v in sets.values()] == [3, 6, 4, 4] and len(rows) == manifest['rows']
    score = {r['arm']: r for r in sets['A']}
    for r in sets['A']:
        assert math.isclose(float(r['value']), int(r['reports']) / int(r['n']), abs_tol=1e-13)
        assert math.isclose(float(r['recall']), int(r['reports']) / 2578, abs_tol=1e-13)
    for r in sets['B'] + sets['C'] + sets['D']:
        assert float(r['low']) <= float(r['value']) <= float(r['high'])
    for key in 'BA':
        by = {r['label']: float(r['value']) for r in sets['B'] if r['arm'] == key}
        assert abs(by['ordering'] + by['volume'] - by['total']) < 1e-12
        assert abs(by['total'] - (float(score[key]['value']) - float(score['K']['value']))) < 1e-12
        assert (
            abs(by['ordering'] - sum(0.5 * float(r['value']) / int(r['n']) for r in sets['C'] if r['arm'] == key))
            < 1e-12
        )
    return sets, manifest['description']


def signed(x, pos=None):
    return '0' if abs(x) < 1e-8 else ('+' if x > 0 else '−') + f'{abs(x):g}'


def header(fig, left, top, letter, title, note):
    fig.text(left, top, letter, fontsize=11, fontweight='bold', color=TEAL, va='baseline')
    fig.text(left + 0.034, top, title, fontsize=9.7, fontweight='bold', color=NAVY, va='baseline')
    fig.text(left, top - 0.036, note, fontsize=7.8, color=QUIET, va='baseline')


def chart(fig, rect, grid='x'):
    a = fig.add_axes(rect)
    a.set_axisbelow(True)
    a.grid(axis=grid, color=GRID, linewidth=0.58)
    a.spines[['right', 'top']].set_visible(False)
    a.tick_params(axis='both', length=2.6, width=0.58, pad=3.1, labelsize=7.8, color=ZERO)
    if grid == 'x':
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y', length=0, pad=6.0)
        a.axvline(0, color=ZERO, lw=0.9, zorder=1)
        a.xaxis.set_major_formatter(FuncFormatter(signed))
    return a


def point(a, entry, y, mul=100, digits=2):
    arm = entry['arm']
    colour, symbol = STYLE.get(arm, STYLE['other'])
    lo, x, hi = [mul * float(entry[k]) for k in ['low', 'value', 'high']]
    a.plot([lo, hi], [y, y], lw=1.45, color=colour, solid_capstyle='round', zorder=2)
    a.plot(x, y, marker=symbol, ms=5.6, mec='white', mew=0.6, mfc=colour, zorder=3, linestyle='none')
    val = ('+' if x > 0 else '−') + f'{abs(x):.{digits}f}'
    a.text(
        1.04,
        y,
        val,
        ha='left',
        va='center',
        fontsize=7.75,
        fontweight='bold',
        color=colour,
        transform=a.get_yaxis_transform(),
    )


def operating(a, rows):
    a.set(xlim=(57.0, 74.5), ylim=(91.65, 95.8), xticks=[58, 62, 66, 70, 74], yticks=[92, 93, 94, 95])
    a.set_xlabel('Recall (%)', color=QUIET, labelpad=4.2)
    a.set_ylabel('Precision (%)', color=QUIET, labelpad=3.7)
    settings = {'K': ('Komet', 0, -12, 'left'), 'B': ('B', 0, -12, 'left'), 'A': ('A', -4, 14, 'right')}
    for r in rows:
        key = r['arm']
        col, mark = STYLE[key]
        name, dx, dy, align = settings[key]
        x, y = float(r['recall']) * 100, float(r['value']) * 100
        a.plot(x, y, ms=6.5, marker=mark, mfc=col, mec='white', mew=0.6, zorder=4)
        a.annotate(
            name,
            (x, y),
            xytext=(dx, dy),
            textcoords='offset points',
            fontsize=8.2,
            ha=align,
            va='center',
            color=col,
            fontweight='bold',
        )
        a.annotate(
            f'{int(r["reports"]):,} / {int(r["n"]):,}',
            (x, y),
            xytext=(dx, dy - 9 if dy < 0 else dy + 10),
            textcoords='offset points',
            fontsize=7.55,
            ha=align,
            va='center',
            color=col,
        )


def draw(data, description, out, png):
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(184 / 25.4, 148 / 25.4))
    header(fig, 0.018, 0.954, 'A', 'Operating points', 'Each cutoff maximises validation MCC.')
    header(fig, 0.527, 0.954, 'B', 'What changes precision?', 'Each partition is compared with historical Komet.')
    header(fig, 0.018, 0.489, 'C', 'Reports at equal call counts', 'Both methods return the same number of pairs.')
    header(fig, 0.527, 0.489, 'D', 'Choosing the training reference', 'Stronger versus weaker protein support.')
    a = chart(fig, [0.100, 0.622, 0.368, 0.249], 'both')
    b = chart(fig, [0.637, 0.622, 0.279, 0.249])
    c = chart(fig, [0.142, 0.155, 0.272, 0.251])
    d = chart(fig, [0.675, 0.155, 0.241, 0.251])
    operating(a, data['A'])
    labels = {'ordering': 'Ordering', 'volume': 'Call volume', 'total': 'Net'}
    b.set(xlim=(-8.55, 6.05), ylim=(2.56, -0.57), xticks=[-8, -4, 0, 4], yticks=range(3))
    b.set_yticklabels(list(labels.values()))
    b.axhline(1.50, color=GRID, lw=0.85)
    for r in data['B']:
        y = list(labels).index(r['label']) + (-0.165 if r['arm'] == 'B' else 0.165)
        point(b, r, y)
    b.set_xlabel('Precision difference (pp)', color=QUIET, labelpad=4.2)
    c.set(xlim=(-25, 139), ylim=(3.57, -0.57), xticks=[0, 40, 80, 120], yticks=range(4))
    c.axhline(1.50, color=GRID, lw=0.85)
    c.set_yticklabels([f'{r["arm"]}   {int(r["n"]):,}' for r in data['C']])
    for i, r in enumerate(data['C']):
        point(c, r, i, mul=1, digits=0)
    c.set_xlabel('Extra reports over Komet', color=QUIET, labelpad=4.2)
    d.set(xlim=(-0.7, 11.5), ylim=(3.57, -0.57), xticks=[0, 3, 6, 9], yticks=range(4))
    d.set_yticklabels(['Full  ·  59', 'Half  ·  59', 'Earlier  ·  59', 'Top eight  ·  422'])
    d.axhline(2.5, color=GRID, lw=0.85)
    for i, r in enumerate(data['D']):
        point(d, r, i)
    d.set_xlabel('Concordance difference (pp)', color=QUIET, labelpad=4.2)
    fig.text(
        0.018,
        0.033,
        'BioSNAP held-protein development   •   5,340 pairs   •   436 proteins   •   95% intervals   •   pp = percentage points',
        color=QUIET,
        fontsize=7.45,
    )
    meta = {'Title': TITLE, 'Subject': description, 'Creator': 'AIGIS research', 'CreationDate': None, 'ModDate': None}
    fig.savefig(out / (STEM + '.pdf'), metadata=meta)
    svg = out / (STEM + '.svg')
    fig.savefig(svg, metadata={'Title': TITLE, 'Description': description, 'Creator': 'AIGIS research', 'Date': None})
    svg.write_text(
        '\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines()) + '\n',
        encoding='utf8',
        newline='\n',
    )
    if png:
        fig.savefig(out / (STEM + '.png'), dpi=210)
    plt.close(fig)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--png', action='store_true')
    a = p.parse_args()
    draw(*source(), a.out, a.png)
