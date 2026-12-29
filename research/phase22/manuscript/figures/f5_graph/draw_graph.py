"""Render all twenty effects in the held-protein graph comparison."""

from pathlib import Path
import argparse, csv, hashlib, json
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
STEM = 'F5_graph_controls'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET, PALE = '#142D41', '#425B70', '#DCE5EB'
W = 184 * 72 / 25.4
H = 166 * 72 / 25.4
mpl.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 8.2,
        'text.color': INK,
        'axes.unicode_minus': True,
        'axes.edgecolor': '#9AAFBA',
        'axes.linewidth': 0.55,
        'xtick.color': QUIET,
        'pdf.fonttype': 42,
        'svg.fonttype': 'path',
        'svg.hashsalt': 'aigis-f5-graph-constraints',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    }
)


def lab(fig, x, y, text, size=8.2, align='left', weight='normal', color=INK):
    return fig.text(x / W, y / H, text, ha=align, va='center', fontweight=weight, color=color, fontsize=size)


def line(fig, x0, x1, y, color=PALE, width=0.7):
    fig.add_artist(Line2D([x0 / W, x1 / W], [y / H, y / H], transform=fig.transFigure, color=color, linewidth=width))


def marker(fig, x, y, shape, color):
    fig.add_artist(
        Line2D(
            [x / W],
            [y / H],
            marker=shape,
            color=color,
            markersize=6.5,
            markeredgecolor='white',
            markeredgewidth=0.55,
            linestyle='None',
            transform=fig.transFigure,
        )
    )


def signed(v, decimals=2):
    return format(v, f'+.{decimals}f').replace('-', '−')


def title(fig, x, y, letter, heading, sub):
    lab(fig, x, y, letter, 11.7, weight='bold', color=TEAL)
    lab(fig, x + 16, y, heading, 10.3, weight='bold', color=NAVY)
    lab(fig, x, y - 15, sub, 8.15, color=QUIET)


def panel(fig, side, bottom, height, letter, rows, domain, ticks, strip, lo, hi):
    left = 10 + side * (W / 2 + 5)
    end = left + W / 2 - 25
    start = left + strip
    finish = end - 36
    axis = fig.add_axes([start / W, bottom / H, (finish - start) / W, height / H])
    axis.set_xlim(*domain)
    axis.set_ylim(0, 1)
    axis.set_xticks(ticks, [str(x).replace('-', '−') for x in ticks])
    axis.set_yticks([])
    axis.tick_params(axis='x', labelsize=7.7, length=2.3, width=0.55, pad=3.4)
    for k in ['top', 'left', 'right']:
        axis.spines[k].set_visible(False)
    for tick in ticks:
        axis.axvline(tick, color='#7D95A8' if tick == 0 else PALE, linewidth=0.95 if tick == 0 else 0.47, zorder=0)
    for y in hi:
        axis.axhline(y, color=PALE, linewidth=0.45, zorder=0)
    seen = set()
    for j, (record, y) in enumerate(zip(rows, lo, strict=True)):
        label = record['label']
        if label not in seen:
            center = sum(h for row, h in zip(rows, lo, strict=True) if row['label'] == label) / sum(
                row['label'] == label for row in rows
            )
            lab(fig, left, bottom + height * center, label, 8.15, color=INK)
            seen.add(label)
        if letter in 'AB':
            color, shape = (TEAL, 'o') if j % 2 == 0 else (NAVY, 'D')
        elif letter == 'C':
            color, shape = (TEAL, 'o') if j < 3 else (NAVY, 's')
        else:
            color, shape = (OCHRE, 'D') if j == 0 else (TEAL, 'o')
        v, lower, upper = [float(record[q]) for q in ('effect', 'low', 'high')]
        assert domain[0] < lower <= v <= upper < domain[1]
        if record['sensitivity'] != 'none':
            a, b = float(record['outer_low']), float(record['outer_high'])
            assert domain[0] < a <= v <= b < domain[1]
            axis.plot([a, b], [y, y], lw=0.74, color=color, solid_capstyle='butt', zorder=1)
            axis.vlines([a, b], y - 0.024, y + 0.024, color=color, linewidth=0.74, zorder=1)
        narrow = letter in 'CD' and upper - lower < 1.5
        if narrow:
            axis.vlines([lower, upper], y - 0.030, y + 0.030, color=color, linewidth=0.75, zorder=1)
            annotation = lab(
                fig,
                start + (finish - start) * 0.37,
                bottom + height * y,
                f'[{signed(lower)}, {signed(upper)}]',
                7.3,
                color=QUIET,
            )
            annotation.set_bbox(dict(facecolor='white', edgecolor='none', pad=1.5))
        axis.plot([lower, upper], [y, y], lw=0.9 if narrow else 2.3, color=color, solid_capstyle='round', zorder=2)
        axis.plot(
            v,
            y,
            marker=shape,
            ls='None',
            markersize=2.6 if narrow else 6.15 if shape == 'o' else 5.7,
            color=color,
            markeredgewidth=0.25 if narrow else 0.64,
            markeredgecolor='white',
            zorder=3,
        )
        lab(
            fig,
            end,
            bottom + height * y,
            signed(v, 0 if letter == 'B' else 2),
            8.2,
            align='right',
            weight='bold',
            color=color,
        )


def render():
    info = json.loads((HERE / 'sources.json').read_bytes())
    data = HERE / 'plot.tsv'
    assert hashlib.sha256(data.read_bytes()).hexdigest() == info['sha256']
    with data.open(encoding='utf8', newline='') as fp:
        rows = list(csv.DictReader(fp, delimiter='\t'))
    assert len(rows) == 20 and info['held'] == 5340 and info['reports'] == 2578
    table = {k: [r for r in rows if r['panel'] == k] for k in 'ABCD'}
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    right = W / 2 + 15
    lab(fig, 10, 453, 'BioSNAP  /  Held proteins', 11.4, weight='bold', color=NAVY)
    lab(
        fig,
        W - 10,
        453,
        '5,340 development pairs     ·     2,578 reports     ·     436 proteins',
        8.35,
        align='right',
        color=QUIET,
    )
    line(fig, 10, W - 10, 438, color='#AAC0CC')
    marker(fig, 14, 423, 'o', TEAL)
    lab(fig, 22, 423, 'Graph + walks', 8.25, weight='bold', color=TEAL)
    marker(fig, 104, 423, 'D', NAVY)
    lab(fig, 112, 423, 'Plus reciprocal model', 8.25, weight='bold', color=NAVY)
    line(fig, right, right + 14, 423, color=NAVY, width=2.3)
    lab(fig, right + 20, 423, 'Paired 95% interval', 8.15, color=QUIET)
    line(fig, right + 127, right + 141, 423, color=NAVY, width=0.76)
    lab(fig, right + 147, 423, 'Sensitivity interval', 8.15, color=QUIET)
    title(fig, 10, 398, 'A', 'Validation thresholds', 'Change from Komet in percentage points')
    title(fig, right, 398, 'B', 'Equal call budgets', 'Additional reports recovered over Komet')
    panel(
        fig, 0, 262, 104, 'A', table['A'], (-11.5, 31.5), [-10, 0, 10, 20, 30], 47, [0.852, 0.652, 0.364, 0.164], [0.51]
    )
    panel(
        fig,
        1,
        262,
        104,
        'B',
        table['B'],
        (-74, 218),
        [-50, 0, 50, 100, 150, 200],
        37,
        [0.905, 0.775, 0.575, 0.445, 0.245, 0.115],
        [0.675, 0.345],
    )
    lab(fig, 10, 231, 'Thin intervals re-estimate both validation thresholds.', 7.8, color=QUIET)
    lab(fig, right, 231, 'Thin intervals at 1,629 calls cover 73 alternatives.', 7.8, color=QUIET)
    line(fig, 10, W - 10, 217, color='#AAC0CC')
    title(fig, 10, 197, 'C', 'Which links carry signal?', 'Observed graph minus degree-preserving swaps')
    title(fig, right, 197, 'D', 'When molecules are also held out', 'Strict graph minus each listed comparator')
    space = [0.89, 0.695, 0.5, 0.305, 0.11]
    for side, letter, sep in [(0, 'C', [0.4025]), (1, 'D', [0.7925])]:
        panel(fig, side, 58, 106, letter, table[letter], (-7.5, 20), [-5, 0, 5, 10, 15, 20], 72, space, sep)
    lab(fig, 10, 27, 'Δ AUROC × 100    ·    23 simultaneous contrasts', 7.9, color=QUIET)
    lab(fig, right, 27, 'Δ AUROC × 100    ·    37 simultaneous contrasts', 7.9, color=QUIET)
    lab(
        fig,
        10,
        10,
        'C and D show changes with simultaneous 95% bands. All intervals use 4,096 paired two-way resamples.',
        8.0,
        color=QUIET,
    )
    return fig


def check(fig):
    fig.canvas.draw()
    engine = fig.canvas.get_renderer()
    seen = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer=engine)
        assert box.x0 > 2 and box.y0 > 2 and box.x1 < fig.bbox.x1 - 2 and box.y1 < fig.bbox.y1 - 2, artist.get_text()
        for key, other in seen:
            assert not box.overlaps(other), (key, artist.get_text())
        seen.append((artist.get_text(), box))
    print('Validated', len(seen), 'labels')


def draw(path, png):
    path.mkdir(parents=True, exist_ok=True)
    fig = render()
    check(fig)
    fig.savefig(path / (STEM + '.pdf'), metadata={'Creator': 'AIGIS research', 'CreationDate': None, 'ModDate': None})
    fig.savefig(path / (STEM + '.svg'), metadata={'Creator': 'AIGIS research', 'Date': None})
    svg = path / (STEM + '.svg')
    svg.write_text(
        '\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines()) + '\n',
        encoding='utf8',
        newline='\n',
    )
    if png:
        fig.savefig(path / (STEM + '.png'), dpi=190)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--png', action='store_true')
    z = p.parse_args()
    draw(z.out, z.png)
