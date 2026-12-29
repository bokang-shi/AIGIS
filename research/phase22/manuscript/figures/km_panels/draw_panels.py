"""Render development cross-panel checks from a verified aggregate table."""

from pathlib import Path
import argparse, csv, hashlib, json
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
STEM = 'double_cold_panels'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET, PALE = '#142D41', '#425B70', '#DCE5EB'
W = 184 * 72 / 25.4
H = 156 * 72 / 25.4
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
        'svg.hashsalt': 'aigis-graph-transfer-panels',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    }
)


def lab(fig, x, y, text, size=8.2, align='left', weight='normal', color=INK):
    return fig.text(x / W, y / H, text, ha=align, va='center', fontweight=weight, color=color, fontsize=size)


def line(fig, x0, x1, y, color=PALE, width=0.7):
    fig.add_artist(Line2D([x0 / W, x1 / W], [y / H, y / H], transform=fig.transFigure, color=color, linewidth=width))


def frame(fig, start, finish, base, height, domain, ticks, fmt):
    axis = fig.add_axes([start / W, base / H, (finish - start) / W, height / H])
    axis.set_xlim(*domain)
    axis.set_ylim(0, height)
    axis.set_xticks(ticks, [fmt(x) for x in ticks])
    axis.set_yticks([])
    axis.tick_params(axis='x', labelsize=7.8, length=2, width=0.55, pad=3)
    for k in ['top', 'left', 'right']:
        axis.spines[k].set_visible(False)
    for x in ticks:
        axis.axvline(x, color='#728A9B' if x == 0 else PALE, linewidth=0.95 if x == 0 else 0.5, zorder=0)
    return axis


def render():
    info = json.loads((HERE / 'sources.json').read_bytes())
    path = HERE / 'plot.tsv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256'] and info['expanded'] == 50
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    assert len(rows) == 28
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    lab(fig, 10, 426, 'Double-cold prediction', 11.6, weight='bold', color=NAVY)
    lab(
        fig,
        W - 10,
        426,
        'Development records     ·     Both drug and receptor clusters held out',
        8.25,
        align='right',
        color=QUIET,
    )
    line(fig, 10, W - 10, 413, '#AAC0CC')
    lab(fig, 10, 397, 'A', 11.5, weight='bold', color=TEAL)
    lab(fig, 26, 397, 'Absolute AUROC', 10.4, weight='bold', color=NAVY)
    lab(fig, 10, 383, 'Equal rectangle weights', 8.05, color=QUIET)
    for start, end, color, name, tag, context in [
        (136, 310, NAVY, 'BindingDB', 'bindingdb', '14,928 measured pairs'),
        (W - 185, W - 11, TEAL, 'BioSNAP', 'biosnap', '9,766 reports and sampled nonreports'),
    ]:
        lab(fig, start, 397, name, 10.4, weight='bold', color=color)
        lab(fig, start, 383, context, 8.05, color=QUIET)
        base, height = 263, 106
        axis = frame(fig, start, end - 40, base, height, (0.476, 0.875), [0.50, 0.60, 0.70, 0.80], lambda x: f'{x:.2f}')
        selected = [row for row in rows if row['axis'] == tag]
        benchmark = float(selected[0]['point'])
        axis.axvline(benchmark, ls=(0, (2, 2)), lw=0.76, color=color, alpha=0.65, zorder=0)
        for row, y in zip(selected, [98, 82, 62, 46, 30, 10], strict=True):
            idx = int(row['order'])
            val = float(row['point'])
            assert 0.476 < val < 0.875
            if tag == 'bindingdb':
                lab(fig, 10, base + y, row['label'], 8.3, weight='bold' if idx == 0 else 'normal')
            shade = color if idx in [0, 1] else OCHRE if idx == 2 else QUIET
            if idx > 1:
                axis.plot([val, benchmark], [y, y], linewidth=1.4, color='#C2D0D8', zorder=1)
            axis.plot(
                val,
                y,
                marker='D' if idx == 0 else 's' if idx == 2 else 'o',
                linestyle='none',
                markerfacecolor='white' if idx == 1 else shade,
                markeredgecolor=shade,
                markersize=5.6,
                markeredgewidth=1,
                zorder=2,
            )
            lab(
                fig,
                end,
                base + y,
                format(val, '.5f'),
                8.25,
                align='right',
                weight='bold' if idx == 0 else 'normal',
                color=shade,
            )
        for y in (72, 20):
            axis.axhline(y, color=PALE, linewidth=0.48, zorder=0)
    lab(
        fig,
        10,
        232,
        'The quarter-weight addition uses the relative graph. Each dashed line marks its panel’s original reference.',
        8.15,
        color=QUIET,
    )
    line(fig, 10, W - 10, 218, '#AAC0CC')
    for side, letter, title in [(0, 'B', 'Within protein'), (1, 'C', 'Within drug')]:
        left = 10 + side * (W / 2 + 5)
        end = left + W / 2 - 25
        lab(fig, left, 202, letter, 11.5, weight='bold', color=TEAL)
        lab(fig, left + 16, 202, title, 10.3, weight='bold', color=NAVY)
        lab(fig, left, 188, 'BioSNAP effect minus BindingDB effect, × 100', 8.15, color=QUIET)
        base, height = 49, 128
        axis = frame(
            fig, left + 78, end - 34, base, height, (-11, 32), [-10, 0, 10, 20, 30], lambda x: str(x).replace('-', '−')
        )
        selected = [row for row in rows if row['panel'] == letter]
        for y in (78, 46, 31):
            axis.axhline(y, color=PALE, linewidth=0.45, zorder=0)
        for row, y in zip(selected, [119, 103, 87, 69, 55, 38, 23, 8], strict=True):
            idx = int(row['order'])
            shade = TEAL if idx < 3 else OCHRE if idx < 5 else NAVY
            val, lo, hi = [float(row[k]) * 100 for k in ('point', 'lo', 'hi')]
            assert -11 < lo < val < hi < 32
            axis.plot([lo, hi], [y, y], lw=1.7, color=shade, solid_capstyle='butt', zorder=1)
            axis.vlines([lo, hi], y - 2.3, y + 2.3, color=shade, linewidth=0.85, zorder=1)
            axis.plot(
                val,
                y,
                marker='o' if idx < 3 else 'D' if idx < 5 else 's',
                linestyle='none',
                markerfacecolor='white' if idx == 2 else shade,
                markeredgecolor=shade if idx == 2 else 'white',
                markersize=5.8,
                markeredgewidth=1 if idx == 2 else 0.6,
                zorder=2,
            )
            lab(fig, left, base + y, row['label'], 8.15, weight='bold' if idx == 1 else 'normal', color=INK)
            valtxt = format(val, '+.2f').replace('-', '−')
            lab(fig, end, base + y, valtxt, 8.2, align='right', weight='bold', color=shade)
    lab(
        fig,
        10,
        16,
        'Bars show approximate simultaneous 95% intervals over 50 comparisons. Open circles in B and C give one vote per pair.',
        8.05,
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
