"""Verify public aggregate evidence or a protected Linux study without reading assessment labels."""

import argparse, csv, hashlib, io, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def condense(path):
    groups = ('position', 'outcome', 'unit', 'axis', 'subset')
    counts = (
        'rows',
        'entities',
        'changed_slots',
        'changed_pairs',
        'repeat_before',
        'repeat_after',
        'distinct_before',
        'distinct_after',
    )
    totals = {}
    with path.open(encoding='utf8', newline='') as fp:
        for rec in csv.DictReader(fp, delimiter='\t'):
            key = tuple(rec[k] for k in groups)
            row = totals.setdefault(
                key, dict(**dict(zip(groups, key, strict=True)), references=0, **{k: 0 for k in counts})
            )
            row['references'] += 1
            for k in counts:
                row[k] += int(rec[k])
    assert len(totals) == 24
    ordered = []
    for key in sorted(totals):
        item = totals[key]
        assert item['references'] == (96 if key[0] == 'outer' else 864)
        item['slot_fraction'] = item['changed_slots'] / item['rows']
        item['pair_fraction'] = item['changed_pairs'] / item['rows']
        ordered.append(item)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(ordered[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(ordered)
    return buffer.getvalue().encode()


def verify(code, mode, root):
    assert __debug__
    evidence = read(code / 'proof.json')
    for rel, sig in evidence['scripts'].items():
        assert sha(code / rel) == sig['sha256'], rel
    for rel, pin in evidence['shared'].items():
        assert sha(code.parent / 'komet' / rel) == pin, rel
    if mode == 'public':
        doc = read(root / 'manifest.json')
        assert sha(code / 'proof.json') == doc['proof']
        assert sha(root / 'README.md') == doc['readme']
        for rel, info in doc['files'].items():
            path = root / rel
            assert sha(path) == info['sha256'] and path.stat().st_size == info['bytes'], rel
            with path.open('r', encoding='utf8', newline='') as f:
                recs = list(csv.DictReader(f, delimiter='\t'))
            assert len(recs) == info['rows'] and all(None not in v and None not in v.values() for v in recs)
            assert info['source_sha256'] == evidence['aggregate_digests'][rel], rel
        assert set(doc['files']) == set(evidence['aggregate_digests'])
        print('Verified', len(doc['files']), 'published tables and', len(evidence['scripts']), 'files')
    elif mode == 'private':
        for rel, info in evidence['sealed'].items():
            folder = root / rel
            receipt = folder / 'verified.json'
            assert sha(receipt) == info['verified']
            note = read(receipt)
            assert (
                note['policy'] == 'development' and sha(folder / info['issuance']) == note['locked'] == info['issued']
            )
            for name, pin in note['files'].items():
                path = folder / name
                assert sha(path) == pin
                if name == 'movement.tsv':
                    assert digest(condense(path)) == info['condensed']
            print(rel, len(note['files']), 'files checked')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['private', 'public'])
    parser.add_argument('--root', type=Path)
    opt = parser.parse_args()
    if opt.mode == 'private':
        root = opt.root or Path(os.environ['XXII']) / 'results/km_graph'
    else:
        root = opt.root or HERE.parents[1] / 'evidence/km_graph'
    verify(HERE, opt.mode, root)
