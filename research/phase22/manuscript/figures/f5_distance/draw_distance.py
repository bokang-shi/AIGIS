"""Compare fixed receptor workloads and the allocation of the global budget."""

from pathlib import Path
import argparse, hashlib, json
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
STEM = 'F5_receptor_distance'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET, PALE = '#142D41', '#425B70', '#DCE5EB'
W = 184 * 72 / 25.4
H = 143 * 72 / 25.4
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
        'svg.hashsalt': 'aigis-f5-receptor-distance',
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


def scale(fig, left, right, y, h, ends, ticks, zero=False):
    axis = fig.add_axes([left / W, y / H, (right - left) / W, h / H])
    axis.set_xlim(*ends)
    axis.set_ylim(0, h)
    axis.set_xticks(ticks, [str(t).replace('-', '−') for t in ticks])
    axis.tick_params(axis='x', length=2.4, pad=3.7, width=0.5, labelsize=7.75)
    axis.set_yticks([])
    for side in ['top', 'left', 'right']:
        axis.spines[side].set_visible(False)
    for tick in ticks:
        axis.axvline(
            tick,
            color='#7895AA' if zero and tick == 0 else PALE,
            linewidth=0.9 if zero and tick == 0 else 0.5,
            zorder=0,
        )
    return axis


def render():
    path = HERE / 'plot.json'
    proof = json.loads((HERE / 'sources.json').read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == proof['plot']
    payload = json.loads(path.read_bytes())
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    right = W / 2 + 13
    lab(fig, 10, 389, 'BioSNAP  /  Held proteins', 11.4, weight='bold', color=NAVY)
    lab(
        fig,
        W - 10,
        389,
        'F5 development     ·     5,340 pairs     ·     436 held proteins',
        8.2,
        align='right',
        color=QUIET,
    )
    line(fig, 10, W - 10, 376, '#AAC0CC')
    title(
        fig,
        10,
        360,
        'A',
        'The least similar proteins',
        '155 proteins with historical similarity below .15     ·     1,384 candidate pairs     ·     390 reports',
    )
    lab(fig, 10, 323, 'Validation cutoffs', 8.55, weight='bold', color=NAVY)
    lab(fig, 216, 323, 'Reports / calls', 8.1, weight='bold', color=QUIET)
    lab(fig, 402, 323, 'Reports at equal local budgets', 8.55, align='center', weight='bold', color=NAVY)
    marker(fig, 13, 307, 's', TEAL)
    lab(fig, 20, 307, 'Reported', 7.9, color=QUIET)
    marker(fig, 83, 307, 's', OCHRE)
    lab(fig, 90, 307, 'Unreported', 7.9, color=QUIET)
    line(fig, 317, W - 11, 314)
    for x, label in zip([341, 405, 476], ['8 calls', '175 calls', '422 calls'], strict=True):
        lab(fig, x, 305, label, 8.15, align='center', color=QUIET)
    axis = scale(fig, 103, 206, 217, 81, (0, 235), [0, 100, 200])
    for (key, r), v in zip(payload['records'].items(), [70, 50, 30, 10], strict=True):
        y = v + 217
        n = r['threshold_calls']
        tp = r['threshold_reports']
        lab(fig, 10, y, r['label'], 8.05)
        axis.barh(v, tp, height=8, color=TEAL)
        axis.barh(v, n - tp, left=tp, height=8, color=OCHRE)
        lab(fig, 274, y, f'{int(tp):,} / {int(n):,}', 8.4, align='right', weight='bold', color=NAVY)
        for x, k in zip([341, 405, 476], ['local_reference', 'local_graph', 'local_proportional'], strict=True):
            lab(
                fig,
                x,
                y,
                str(int(r[k])),
                8.55,
                align='center',
                weight='bold' if k == 'local_graph' else 'normal',
                color=NAVY,
            )
    line(fig, 10, W - 10, 190, '#AAC0CC')
    title(fig, 10, 174, 'B', 'Within-group budget of 175 calls', 'Additional reports over Komet in the lowest group')
    title(fig, right, 174, 'C', 'Panel-wide budget of 1,629 calls', 'Graph minus Komet by receptor similarity')
    line(fig, 11, 23, 141, NAVY, 2.25)
    lab(fig, 28, 141, 'Paired 95%', 7.95, color=QUIET)
    line(fig, 88, 100, 141, NAVY, 0.74)
    lab(fig, 105, 141, '126-comparison band', 7.95, color=QUIET)
    marker(fig, right + 3, 141, 'o', TEAL)
    lab(fig, right + 11, 141, 'Within-group ranking', 7.95, color=QUIET)
    marker(fig, right + 119, 141, 'D', OCHRE)
    lab(fig, right + 127, 141, 'Call allocation', 7.95, color=QUIET)
    left_axis = scale(fig, 87, 207, 62, 68, (-49, 86), [-40, 0, 40, 80], True)
    for (key, r), v in zip(list(payload['records'].items())[1:], [56, 34, 12], strict=True):
        y = 62 + v
        lab(fig, 10, y, 'Graph + reciprocal' if key == 'dual_walk' else r['label'], 7.95)
        a = r['effect']
        lo, hi = a['simultaneous_lo'], a['simultaneous_hi']
        assert -49 < lo < hi < 86
        left_axis.plot([lo, hi], [v, v], color=NAVY, lw=0.77)
        left_axis.vlines([lo, hi], v - 2.5, v + 2.5, linewidth=0.77, color=NAVY)
        left_axis.plot([a['lo'], a['hi']], [v, v], color=NAVY, lw=2.4, solid_capstyle='round')
        left_axis.plot(
            a['difference'], v, marker='o', markersize=5.8, markeredgecolor='white', markeredgewidth=0.62, color=NAVY
        )
        lab(fig, 241, y, signed(a['difference'], 0), 8.45, align='right', weight='bold', color=NAVY)
    axis = scale(fig, right + 68, W - 42, 62, 68, (-105, 105), [-100, -50, 0, 50, 100], True)
    for r, v in zip(payload['allocation'], [60, 44, 28, 8], strict=True):
        y = 62 + v
        lab(fig, right, y, r['label'], 8.05, weight='bold' if v == 8 else 'normal')
        for k, color, marker_shape, offset in [('within_order', TEAL, 'o', 2.8), ('opportunity', OCHRE, 'D', -2.8)]:
            value = r[k]
            axis.plot([0, value], [v + offset] * 2, color=color, lw=1.3)
            axis.plot(
                value,
                v + offset,
                marker=marker_shape,
                markersize=4.7,
                markeredgewidth=0.4,
                markeredgecolor='white',
                color=color,
            )
        lab(fig, W - 10, y, signed(r['total'], 0), 8.35, align='right', weight='bold', color=NAVY)
    axis.axhline(18, color=PALE, linewidth=0.6)
    lab(
        fig,
        10,
        30,
        'Leaving out one protein at a time, the graph recovered 20–27 more reports than Komet at 175 calls.',
        8.2,
        color=QUIET,
    )
    lab(
        fig,
        10,
        13,
        'Panel C shows additional reports. Ranking and allocation terms sum to the number at the right.',
        8.15,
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
