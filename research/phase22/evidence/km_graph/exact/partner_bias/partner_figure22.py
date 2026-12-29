"""Render partner-offset sensitivity from a verified aggregate table."""

from pathlib import Path
import argparse, csv, hashlib, json
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
STEM = 'double_cold_partner_offsets'
NAVY, TEAL, OCHRE = '#173550', '#00736A', '#A65707'
INK, QUIET, PALE = '#142D41', '#425B70', '#DCE5EB'
W = 184 * 72 / 25.4
H = 137 * 72 / 25.4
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
        'svg.hashsalt': 'aigis-historical-partner-offsets',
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


def rows(path):
    with path.open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def render():
    report = json.loads((HERE / 'manifest.json').read_bytes())
    for key in ('points.tsv', 'sensitivity.tsv'):
        assert hashlib.sha256((HERE / key).read_bytes()).hexdigest() == report['files'][key]['sha256']
    values = {r['panel']: r for r in rows(HERE / 'points.tsv') if r['metric'] == 'within_protein'}
    gaps = {(r['panel'], r['contrast']): r for r in rows(HERE / 'sensitivity.tsv') if r['metric'] == 'within_protein'}
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    lab(fig, 11, 370, 'Compound ranking at unfamiliar proteins', 11.8, weight='bold', color=NAVY)
    lab(fig, W - 11, 370, 'Double-cold development', 8.5, align='right', color=QUIET)
    line(fig, 11, W - 11, 357, '#A6BAC6')
    lab(fig, 11, 342, 'A', 11.2, weight='bold', color=TEAL)
    lab(fig, 28, 342, 'Concordance within a protein', 10.2, weight='bold', color=NAVY)
    for x, style, color, tag in [(267, 'o', TEAL, 'Ordinal response'), (396, 's', OCHRE, 'Observation support')]:
        lab(fig, x + 10, 342, tag, 8.3, color=color, weight='bold')
        fig.add_artist(
            Line2D(
                [x / W],
                [342 / H],
                transform=fig.transFigure,
                marker=style,
                markerfacecolor=color if style == 'o' else 'white',
                markeredgecolor=color,
                markersize=5,
            )
        )
    lab(
        fig,
        11,
        327,
        'Each mixed protein has equal weight in its rectangle. A tie contributes one half.',
        8.4,
        color=QUIET,
    )
    for left, key, title, sub in [
        (11, 'bindingdb', 'BindingDB', '14,928 measured pairs'),
        (274, 'biosnap', 'BioSNAP', '9,766 reports and sampled nonreports'),
    ]:
        lab(fig, left, 308, title, 9.7, weight='bold', color=NAVY)
        lab(fig, left + 236, 308, sub, 7.8, align='right', color=QUIET)
        ax = fig.add_axes([(left + 22) / W, 183 / H, 214 / W, 111 / H])
        ax.set_xlim(0.0, 214.0)
        ax.set_ylim(0.49, 0.727)
        ax.set_yticks([0.5, 0.6, 0.7], ['.50', '.60', '.70'])
        ax.set_xticks([53, 160], ['Local', 'Centred'])
        ax.tick_params(axis='both', length=0, pad=3, labelsize=8.2, colors=QUIET)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='y', color=PALE, linewidth=0.7)
        for label, shape, color in [('rank', 'o', TEAL), ('support', 's', OCHRE)]:
            pts = [float(values[key][label + k]) for k in ('_near', '')]
            locations = [53, 160] if key != 'bindingdb' else [53, 155 if label == 'rank' else 165]
            ax.plot(
                locations,
                pts,
                color=color,
                lw=1.5,
                marker=shape,
                ms=5.7,
                mfc=color if shape == 'o' else 'white',
                mec=color,
                mew=1.1,
                zorder=5 if shape == 'o' else 4,
            )
            for j, (x, y) in enumerate(zip(locations, pts, strict=True)):
                direction = -1 if j == 0 else 1
                dy = (
                    (3 if j == 0 and label == 'rank' else 0)
                    if key != 'bindingdb'
                    else (3 if j == 0 else -7) * (1 if label == 'rank' else -1)
                )
                yw = (0.727 - 0.49) * dy / 111
                if dy:
                    ax.plot([x + direction * 3, x + direction * 11], [y, y + yw], color=color, lw=0.65)
                ax.text(
                    x + direction * (13 if dy else 6),
                    y + yw,
                    f'{y:.4f}',
                    ha='right' if j == 0 else 'left',
                    va='center',
                    fontweight='bold',
                    color=color,
                    fontsize=8.2,
                )
    line(fig, 11, W - 11, 161)
    lab(fig, 11, 145, 'B', 11.3, weight='bold', color=TEAL)
    lab(fig, 28, 145, 'How much of the ordinal advantage remains?', 10.2, weight='bold', color=NAVY)
    lab(
        fig,
        11,
        130,
        'Positive gaps favour ordinal response. The reduction is the local gap minus the centred gap.',
        8.15,
        color=QUIET,
    )
    entries = [
        ('unadjusted', 'Local gap', 93, NAVY),
        ('centred', 'Centred gap', 72, TEAL),
        ('removed', 'Reduction', 51, OCHRE),
    ]
    for key, title, y, color in entries:
        lab(fig, 11, y, title, 8.5, weight='bold' if key == 'removed' else 'normal', color=color)
    for x0, x1, last, tag, title in [(102, 242, 294, 'bindingdb', 'BindingDB'), (316, 456, 510, 'biosnap', 'BioSNAP')]:
        lab(fig, x0, 112, title, 9.2, weight='bold', color=NAVY)
        axis = frame(
            fig,
            x0,
            x1,
            40,
            64,
            (-0.105, 0.255),
            [-0.1, 0.0, 0.1, 0.2],
            lambda x: '0' if not x else f'{x:+.1f}'.replace('-', '−'),
        )
        for key, label, y, color in entries:
            info = gaps[tag, key]
            low, value, high = [float(info[k]) for k in ('simultaneous_lo', 'delta', 'simultaneous_hi')]
            assert -0.105 < low <= value <= high < 0.255
            axis.plot([low, high], [y - 40] * 2, lw=1.25, color=color, solid_capstyle='round')
            axis.plot(value, y - 40, marker='D' if key == 'removed' else 'o', ms=4.5, color=color)
            lab(
                fig,
                last,
                y,
                f'{value:+.5f}'.replace('-', '−'),
                8.3,
                align='right',
                weight='bold' if key == 'removed' else 'normal',
                color=color,
            )
    lab(
        fig,
        11,
        12,
        'Bars give approximate simultaneous 95% bounds derived from 48 paired contrasts. All records are development data.',
        7.9,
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
