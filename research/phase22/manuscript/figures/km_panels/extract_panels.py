"""Select a declared subset of the double-cold development figures. No labels required."""

from pathlib import Path
import argparse, csv, json, hashlib

ABSOLUTE = (
    ('Phase XX reference', 'rewire', 'anchor'),
    ('Reference + ¼ graph', 'rewire', 'add_relative__all__balanced__0.25'),
    ('Relative graph', 'rewire', 'relative__all__balanced'),
    ('Merged sign layers', 'fixed', 'support__balanced'),
    ('Rewired graph', 'rewire', 'relative__swapped__balanced'),
    ('Exact interaction', 'exact/product', 'main'),
)
CHANGES = (
    ('Static graph', 'static_graph', False),
    ('Relative graph', 'relative_graph', False),
    ('Pair weighting', 'relative_graph', True),
    ('Retain signs', 'signed_graph', False),
    ('Sign stress test', 'maximal_sign_change', False),
    ('Product identity', 'product_identity', False),
    ('Catalogue', 'catalogue_alone', False),
    ('With sequence', 'catalogue_given_sequence', False),
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract(root, out):
    path = root / 'manifest.json'
    meta = json.loads(path.read_bytes())
    assert meta['development_only'] and meta['retrospective']
    files = {}

    def read(key):
        name = key + '.tsv'
        src = root / name
        dig = sha(src)
        assert meta['files'][name]['sha256'] == dig
        files[name] = dig
        with src.open(newline='', encoding='utf8') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        assert len(rows) == meta['files'][name]['rows']
        return rows

    records = []
    lookup = {(r['panel'], r['study'], r['method']): r for r in read('scores')}
    for tag in ('bindingdb', 'biosnap'):
        for order, (label, study, key) in enumerate(ABSOLUTE):
            raw = lookup[(tag, study, key)]
            assert (int(raw['n']), int(raw['positive'])) == {'bindingdb': (14928, 5640), 'biosnap': (9766, 5001)}[tag]
            records.append(
                dict(
                    panel='A',
                    order=order,
                    label=label,
                    axis=tag,
                    metric='auroc',
                    study=study,
                    first=key,
                    second='none',
                    point=raw['auroc'],
                    lo='na',
                    hi='na',
                )
            )
    table = {(r['experiment'], r['metric']): r for r in read('contrasts') + read('pair_weighted')}
    assert len(table) == 50
    for panel, axis in [('B', 'protein'), ('C', 'drug')]:
        for order, (label, exp, pair) in enumerate(CHANGES):
            metric = ('pairs_' if pair else 'within_') + axis
            r = table[exp, metric]
            records.append(
                dict(
                    panel=panel,
                    order=order,
                    label=label,
                    axis=axis,
                    metric=metric,
                    study=r['study'],
                    first=r['first'],
                    second=r['second'],
                    point=r['gap'],
                    lo=r['expanded_lo'],
                    hi=r['expanded_hi'],
                )
            )
    assert len(records) == 28
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'plot.tsv'
    with dest.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    info = dict(files=files, panel_manifest=sha(path), sha256=sha(dest), expanded=50)
    (out / 'sources.json').write_bytes((json.dumps(info, sort_keys=True, indent=2) + '\n').encode())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panels', type=Path)
    p.add_argument('--out', type=Path, required=True)
    opt = p.parse_args()
    extract(opt.panels, opt.out)
