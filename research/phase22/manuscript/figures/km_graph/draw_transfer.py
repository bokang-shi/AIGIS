"""Draw the historical-support and paired-placement figure with no private data."""

import argparse, csv, hashlib, json
from pathlib import Path
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
STEM = 'Double_cold_graph_transfer'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET = '#142D41', '#41586C'
GRID, ZERO = '#DCE5EB', '#8495A5'
STYLE = {
    'bindingdb': (NAVY, 'D'),
    'biosnap': (TEAL, 'o'),
    'anchor': (NAVY, 'D'),
    'observed': (TEAL, 'o'),
    'vertex_median': (OCHRE, 's'),
}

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
        'svg.hashsalt': 'aigis-double-cold-support',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    }
)


def inputs():
    details = json.loads((HERE / 'sources.json').read_bytes())
    points = HERE / 'plot.tsv'
    assert hashlib.sha256(points.read_bytes()).hexdigest() == details['sha256']
    with points.open(encoding='utf8', newline='') as h:
        rows = list(csv.DictReader(h, delimiter='\t'))
    assert len(rows) == details['rows'] == 38
    panels = {k: [r for r in rows if r['panel'] == k] for k in 'ABCD'}
    assert [len(x) for x in panels.values()] == [10, 10, 6, 12]
    for row in panels['B'] + panels['C']:
        assert float(row['lower']) <= float(row['value']) <= float(row['upper'])
    return panels, details


def header(fig, left, top, letter, title, note):
    fig.text(left, top, letter, color=TEAL, fontsize=11, fontweight='bold')
    fig.text(left + 0.034, top, title, color=NAVY, fontsize=9.65, fontweight='bold')
    fig.text(left, top - 0.036, note, color=QUIET, fontsize=7.75)


def key(fig, entries, point):
    marks = [
        Line2D(
            [],
            [],
            marker=STYLE[tag][1],
            linestyle='none',
            markersize=5.8,
            markerfacecolor=STYLE[tag][0],
            markeredgecolor='white',
            markeredgewidth=0.4,
            label=label,
        )
        for tag, label in entries
    ]
    fig.legend(
        handles=marks,
        ncol=len(entries),
        frameon=False,
        fontsize=7.65,
        loc='center',
        bbox_to_anchor=point,
        handletextpad=0.18,
        columnspacing=1.0,
        borderpad=0,
        handlelength=1.25,
    )


def panel(fig, rect, labels, limits, ticks, caption, reference, kind):
    a = fig.add_axes(rect)
    a.set_axisbelow(True)
    a.grid(axis='x', color=GRID, lw=0.58)
    a.spines[['left', 'top', 'right']].set_visible(False)
    a.set(xlim=limits, ylim=(len(labels) - 0.48, -0.52), xticks=ticks, yticks=range(len(labels)))
    a.axvline(reference, color=ZERO, lw=0.85, zorder=1, linestyle='-' if kind == 'delta' else (0, (3, 2)))
    a.set_yticklabels(labels)
    a.tick_params(axis='both', length=2.6, width=0.58, pad=3.1, labelsize=7.75, color=ZERO)
    a.tick_params(axis='y', length=0, pad=5.15)
    if kind == 'delta':
        a.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: '0' if abs(x) < 0.00001 else ('+' if x > 0 else '−') + f'{abs(x):g}')
        )
    a.set_xlabel(caption, color=QUIET, labelpad=4.1, fontsize=7.85)
    return a


def dot(a, x, y, tag, lower=None, upper=None, size=5.25):
    c, m = STYLE[tag]
    if lower is not None:
        a.plot([lower, upper], [y, y], color=c, lw=1.15, zorder=2, solid_capstyle='round')
        a.plot([lower, upper], [y, y], color=c, ls='', marker='|', markersize=3.6, mew=0.75, zorder=2)
    a.plot([x], [y], color=c, ls='', marker=m, mfc=c, mec='white', mew=0.55, ms=size, zorder=3)


def interval(a, entries, labels):
    for r in entries:
        i = labels.index(r['condition'])
        y = i + (-0.154 if r['series'] == 'bindingdb' else 0.154)
        x, lo, hi = [100 * float(r[k]) for k in ('value', 'lower', 'upper')]
        dot(a, x, y, r['series'], lo, hi)
        num = f'{x:+.2f}'.replace('-', '−')
        a.text(
            1.025,
            y,
            num,
            va='center',
            ha='left',
            fontsize=7.5,
            color=STYLE[r['series']][0],
            transform=a.get_yaxis_transform(),
        )


def draw(rows, notes, out, png):
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(184 / 25.4, 165 / 25.4))
    key(
        fig,
        [
            ('bindingdb', 'BindingDB   ·   14,928 measured pairs'),
            ('biosnap', 'BioSNAP   ·   9,766 reports and sampled nonreports'),
        ],
        (0.50, 0.971),
    )
    header(
        fig, 0.018, 0.908, 'A', 'Two tasks under simultaneous exclusion', 'Mean AUROC over 96 development rectangles.'
    )
    header(fig, 0.527, 0.908, 'B', 'What changes when the graph changes?', 'Aligned model minus the indicated control.')
    header(fig, 0.018, 0.456, 'C', 'Does the interaction sketch add value?', 'AUROC gain over each reference model.')
    header(
        fig, 0.527, 0.456, 'D', 'Dependence among BindingDB motifs', 'Each reweighting uses the same issued forecasts.'
    )
    a = panel(
        fig,
        [0.172, 0.565, 0.294, 0.273],
        ['History sum', 'Support only', 'Signed graph', 'Phase XX anchor', 'Projection'],
        (0.46, 0.91),
        [0.50, 0.60, 0.70, 0.80, 0.90],
        'AUROC',
        0.5,
        'score',
    )
    a.axhline(3.5, color=GRID, lw=0.78)
    for r in rows['A']:
        x = float(r['value'])
        y = ['history', 'support', 'aligned', 'anchor', 'projection'].index(r['condition'])
        dot(a, x, y, r['series'], size=5.8)
        a.annotate(
            f'{x:.3f}',
            (x, y),
            xytext=(0, 6),
            textcoords='offset points',
            bbox=dict(facecolor='white', edgecolor='none', pad=0.4),
            va='bottom',
            ha='center',
            fontsize=7.4,
            color=STYLE[r['series']][0],
        )
    b = panel(
        fig,
        [0.679, 0.565, 0.242, 0.273],
        ['Rewired pairs', 'Shuffled signs', 'Signs hidden', 'Both degrees', 'Max. change'],
        (-2.9, 11.45),
        [-2, 0, 3, 6, 9],
        'AUROC difference × 100',
        0,
        'delta',
    )
    b.axhline(2.5, color=GRID, lw=0.78)
    interval(b, rows['B'], ['occupancy', 'global', 'support', 'vertex', 'maximum'])
    c = panel(
        fig,
        [0.173, 0.159, 0.235, 0.219],
        ['Shuffled sketch', 'Landmark sum', 'Phase XX anchor'],
        (-1.55, 4.05),
        [-1, 0, 1, 2, 3, 4],
        'AUROC difference × 100',
        0,
        'delta',
    )
    interval(c, rows['C'], ['perm', 'landmark', 'anchor'])
    c.axhline(1.5, color=GRID, lw=0.78)
    d = panel(
        fig,
        [0.698, 0.159, 0.267, 0.219],
        ['All 4,761 cycles', '649 short cycles', 'Equal edges', 'Disjoint groups'],
        (37, 91),
        [40, 50, 60, 70, 80, 90],
        'Conditional concordance (%)',
        50,
        'score',
    )
    for r in rows['D']:
        k = r['series']
        y = ['all', 'four', 'edge', 'cluster'].index(r['condition']) + {
            'anchor': -0.188,
            'observed': 0,
            'vertex_median': 0.188,
        }[k]
        dot(d, float(r['value']) * 100, y, k, size=5.35)
    d.axhline(0.5, color=GRID, lw=0.78)
    key(fig, [('anchor', 'Anchor'), ('observed', 'Sketch'), ('vertex_median', 'Control median')], (0.765, 0.066))
    fig.text(0.018, 0.061, 'Bars show nominal paired 95% intervals.', color=QUIET, fontsize=7.45)
    fig.text(
        0.018,
        0.021,
        'Each rectangle excludes both endpoint groups. The projection uses the candidate table. Motifs can share edges.',
        fontsize=7.45,
        color=QUIET,
    )
    fig.savefig(
        out / (STEM + '.pdf'),
        metadata={
            'Title': notes['name'],
            'Subject': notes['description'],
            'Creator': 'AIGIS research',
            'CreationDate': None,
            'ModDate': None,
        },
    )
    svg = out / (STEM + '.svg')
    fig.savefig(
        svg,
        metadata={
            'Title': notes['name'],
            'Description': notes['description'],
            'Creator': 'AIGIS research',
            'Date': None,
        },
    )
    svg.write_text(
        '\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines()) + '\n',
        encoding='utf8',
        newline='\n',
    )
    if png:
        fig.savefig(out / (STEM + '.png'), dpi=210)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--png', action='store_true')
    cfg = p.parse_args()
    draw(*inputs(), cfg.out, cfg.png)
