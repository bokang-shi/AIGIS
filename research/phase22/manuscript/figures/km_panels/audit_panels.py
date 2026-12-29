"""Recalculate each panel value directly from the parent development tables with independent interval arithmetic."""

import argparse, csv, json, math, hashlib
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10), (a, b)


def check(root, panels, figure):
    info = json.loads((figure / 'sources.json').read_bytes())
    assert sha(figure / 'plot.tsv') == info['sha256'] and info['expanded'] == 50
    assert sha(panels / 'manifest.json') == info['panel_manifest']
    for key, digest in info['files'].items():
        assert sha(panels / key) == digest
    source = json.loads((panels / 'sources.json').read_bytes())
    data = {}
    for study in ('rewire', 'fixed', 'exact/product', 'exact/views'):
        for panel in ('bindingdb', 'biosnap'):
            raw = root / study / panel
            for key, cols in [('summary', ['method']), ('comparisons', ['method', 'reference'])]:
                inp = raw / (key + '.tsv')
                assert sha(inp) == source[inp.relative_to(root).as_posix()]['sha256']
                items = read(inp)
                table = {tuple(row[k] for k in cols): row for row in items}
                assert len(table) == len(items) > 0
                data[study, panel, key] = table
    table = read(figure / 'plot.tsv')
    assert len(table) == 28
    panels = {k: [] for k in ('A', 'B', 'C')}
    # 1 - .05/(2 x 2 x 50) is .99975. Check by the Gaussian CDF using erf.
    z = 3.480756404346242
    near((1 + math.erf(z / math.sqrt(2))) * 0.5, 0.99975)
    bands = 0
    for row in table:
        section = row['panel']
        panels[section].append(row['order'])
        m = row['metric']
        study = row['study']
        x, y = row['first'], row['second']
        if section == 'A':
            assert row['axis'] in ('bindingdb', 'biosnap') and m == 'auroc' and y == 'none'
            near(row['point'], data[study, row['axis'], 'summary'][x,][m])
            assert row['lo'] == row['hi'] == 'na'
        else:
            assert row['axis'] == ('protein' if section == 'B' else 'drug')
            assert m == ('pairs_' if row['order'] == '2' else 'within_') + row['axis']
            centers = []
            limits = []
            for panel in ('biosnap', 'bindingdb'):
                base = data[study, panel, 'summary']
                center = float(base[x,][m]) - float(base[y,][m])
                contrast = data[study, panel, 'comparisons'][x, y]
                near(center, contrast[m])
                lo, hi = (float(contrast[m + k]) for k in ('_lo', '_hi'))
                # Reconstruct each marginal endpoint individually, then subtract intervals.
                centers.append(center)
                limits.append([center + (boundary - center) * z / 1.96 for boundary in (lo, hi)])
            near(row['point'], centers[0] - centers[1])
            near(row['lo'], limits[0][0] - limits[1][1])
            near(row['hi'], limits[0][1] - limits[1][0])
            bands += 1
    assert bands == 16 and panels['A'] == list(map(str, range(6))) * 2
    assert panels['B'] == panels['C'] == list(map(str, range(8)))
    print('Verified 12 absolute AUROCs and 16 paired differences and simultaneous bands against the original panels.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Path to km_graph evidence directory')
    p.add_argument('--panels', type=Path, help='By default use panels under root')
    p.add_argument('--figure', type=Path, default=Path(__file__).resolve().parent)
    opt = p.parse_args()
    check(opt.root, opt.panels or opt.root / 'panels', opt.figure)
