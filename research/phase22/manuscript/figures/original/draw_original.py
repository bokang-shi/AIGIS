"""Generate the matched K curves using public aggregate score tables only."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

BASE = Path(__file__).resolve().parent
INPUT = BASE.parents[2] / 'evidence' / 'biology' / 'replay'
DARK = '#143A33'
GREEN = '#006746'
BLUE = '#176792'
GRID = '#D9E3E0'
GREY = '#4B6464'
HUES = [GREEN, BLUE]
STRATEGY = ['Independent', 'Joint']
IDS = ['ind', 'joint']
ORDERS = ['previous', 'xx', 'final_target']
K = np.arange(1, 11)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.4, 'axes.labelcolor': DARK,
                     'text.color': DARK, 'axes.edgecolor': GRID, 'xtick.color': GREY,
                     'ytick.color': GREY, 'svg.fonttype': 'none', 'svg.hashsalt': 'AIGIS',
                     'pdf.fonttype': 42, 'axes.titlepad': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False})


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(name):
    with (INPUT / name).open(encoding='utf-8-sig', newline='') as reader:
        return list(csv.DictReader(reader, delimiter='\t'))


def draw(base):
    base.mkdir(exist_ok=True, parents=True)
    raw = rows('curves.tsv')
    scores = {r['policy']: r for r in rows('scores.tsv')}
    index = {(r['policy'], int(r['k'])): r for r in raw}
    assert len(index) == len(raw) == 10 * len(scores)

    def series(mode, variant, key):
        return np.asarray([float(index[(mode + '_' + variant, k)][key]) for k in K])

    fig, axes = plt.subplots(2, 2, figsize=(7.26, 5.35))
    fig.subplots_adjust(left=.091, right=.969, top=.89, bottom=.125, hspace=.68, wspace=.285)
    for j, (mode, hue, name) in enumerate(zip(IDS, HUES, STRATEGY)):
        ax = axes[0, j]
        for i, (order, color, style, label) in enumerate(zip(
                ORDERS, ['#818787', DARK, hue], [':', '--', '-'],
                ['Pre-proteome', 'Phase XX', 'XXII selected'])):
            points = series(mode, order, 'map')
            record = scores[mode + '_' + order]
            assert np.isclose(points[-1], float(record['map10']), atol=1.e-9, rtol=0)
            assert int(record['positive']) == 18164
            assert int(record['n']) == 21856
            ax.plot(K, points, color=color, ls=style, lw=[1.3, 1.25, 1.85][i],
                    label=label, marker='o' if i == 2 else None, ms=2.7, zorder=4)
        ax.set_title('AB'[j] + '    ' + name + '   /   MAP@K', loc='left',
                     fontsize=10, fontweight='bold')
        ax.set_ylim(.625, .843)
        ax.set_yticks([.65, .7, .75, .8])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%.2f' % v).lstrip('0')))
        ax.legend(loc='lower right', fontsize=7.45, frameon=False, handlelength=2.7, labelspacing=.35)

    for j, (key, subtitle) in enumerate([('active', 'Active entries gained'),
                                         ('weak', 'Weak entries gained or lost')]):
        ax = axes[1, j]
        for i, (mode, name, hue) in enumerate(zip(IDS, STRATEGY, HUES)):
            gain = series(mode, 'final_target', key) - series(mode, 'xx', key)
            assert gain[-1] == [[61, 216], [-152, -313]][j][i]
            ax.plot(K, gain, color=hue, lw=1.7, marker='os'[i], ms=3.2, label=name,
                    linestyle='-' if i == 0 else (0, (4, 2)))
        ax.axhline(0, color=GREY, lw=.8)
        ax.set_title('CD'[j] + '    ' + subtitle, loc='left', fontsize=10, fontweight='bold')
        ax.set_ylim((0, 490) if j == 0 else (-390, 420))
        ax.set_yticks([0, 100, 200, 300, 400] if j == 0 else [-300, -150, 0, 150, 300])
        ax.set_xlabel('Returned targets  K', labelpad=6)
    for ax in axes.ravel():
        ax.set_xticks(K)
        ax.set_xlim(.73, 10.27)
        ax.tick_params(length=0, pad=5, labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.65)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .454), fontsize=8,
               ncol=2, frameon=False, title='Change from Phase XX at the same K', title_fontsize=8.2)
    outputs = []
    for ext in ('pdf', 'svg'):
        name = base / ('Original_at_depth.' + ext)
        fig.savefig(name, metadata={'CreationDate': None, 'ModDate': None} if ext == 'pdf'
                    else {'Date': None})
        if ext == 'svg':
            paths = name.read_text(encoding='utf-8').splitlines()
            name.write_text('\n'.join(line.rstrip() for line in paths) + '\n', encoding='utf-8', newline='\n')
        outputs.append(name)
    plt.close(fig)
    manifest = {'sources': {name: sha(INPUT / name) for name in ('scores.tsv', 'curves.tsv')},
                'script': sha(Path(__file__)), 'matplotlib': matplotlib.__version__,
                'numpy': np.__version__, 'figures': {p.name: sha(p) for p in outputs}}
    (base / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)
                                       + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=BASE, type=Path)
    draw(parser.parse_args().out)
