"""Prepare or check the compact aggregate inputs for the F5 biological figure.

Run python extract.py F5_AGGREGATE_ROOT to cross-check the installed plot data.
Use --write only in a separate, fresh output folder when reconstructing it.
The original table digests use UTF-8 text with LF endings for portability.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
TABLES = ('ledger/primary.tsv', 'contrasts/paired.tsv', 'conditional_witness/rates.tsv',
          'budget_witness/points.tsv')
ORDER = ('chemical', 'rotated', 'direct', 'distinct', 'aligned')
TITLE = {
    'chemical': 'Ligand history only',
    'rotated': 'Reassigned protein matches',
    'direct': 'Same ligand only',
    'distinct': 'Other ligands only',
    'aligned': 'Both sources aligned',
}


def text(path):
    return path.read_text(encoding='utf-8').replace('\r\n', '\n')


def digest(path):
    return sha256(text(path).encode('utf-8')).hexdigest()


def records(root, name):
    return list(csv.DictReader(StringIO(text(root / name)), delimiter='\t'))


def one(rows, **criteria):
    result = [row for row in rows if all(row[k] == str(val) for k, val in criteria.items())]
    if len(result) != 1:
        raise ValueError((criteria, len(result)))
    return result[0]


def prepare(root):
    tab, components, conditional, work = [records(root, name) for name in TABLES]
    output = []
    for label in ORDER:
        key = f'ordinary__ligand_{label}_k180'
        row = one(tab, experiment='I', method=key, rule='mcc')
        assert row['n'] == '5340' and row['positive'] == '2578'
        assert (row['role'] == 'primary') == (label == 'aligned')
        data = dict(code=label, display=TITLE[label], auc=row['auc'], ap=row['ap'],
                    drug_macro=row['drug_macro'], protein_macro=row['protein_macro'])
        for axis, count, pairs, field in (
            ('connectivity', 770, 1814, 'drug_macro'),
            ('protein', 422, 16975, 'protein_macro'),
            ('molecule_id', 768, 1736, 'identifier_macro'),
        ):
            current = one(conditional, method='I.' + key, axis=axis)
            assert int(current['mixed_groups']) == count
            assert int(current['positive_nonreport_pairs']) == pairs
            if axis == 'molecule_id':
                data[field] = current['macro']
            else:
                assert abs(float(data[field]) - float(current['macro'])) < 1e-12
        if label == 'chemical':
            assert float(data['identifier_macro']) == .5
        for metric in ('auc', 'drug_macro'):
            for field in ('delta', 'lo', 'hi'):
                data[metric + '_' + field] = ''
            if label != 'aligned':
                item = one(components, experiment='witness', method='I.ordinary__ligand_aligned_k180',
                           reference='I.' + key, metric=metric)
                assert abs(float(item['anchor']) - float(data[metric])) < 1e-12
                for field in ('delta', 'lo', 'hi'):
                    data[metric + '_' + field] = item[field]
        data.update(calls='', reports='', sampled='')
        if label in ('chemical', 'rotated', 'aligned'):
            count = one(work, method=key, budget='Komet_count')
            nums = [float(count[k]) for k in ('calls', 'positives', 'sampled')]
            assert nums[0] == 1629 and all(abs(n - round(n)) < 1e-9 for n in nums)
            data.update(calls='1629', reports=str(round(nums[1])), sampled=str(round(nums[2])))
            assert int(data['reports']) + int(data['sampled']) == 1629
        output.append(data)
    for row in output[:-1]:
        for met in ('auc', 'drug_macro'):
            delta = float(output[-1][met]) - float(row[met])
            assert abs(delta - float(row[met + '_delta'])) < 1e-12
            assert float(row[met + '_lo']) < delta < float(row[met + '_hi'])
    sink = StringIO()
    writer = csv.DictWriter(sink, fieldnames=[k for k in output[0] if k != 'code'] + ['code'], delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(output)
    data = sink.getvalue()
    card = dict(benchmark='R08446', panel='BioSNAP ConPLex held-protein development',
                split=[19375, 2768, 5340], proteins=436, reports=2578, sampled=2762,
                connectivity=2882, starts=3, rounds=180, threshold_free=True,
                policy='Matched total of 1629 calls from the observed Komet validation-MCC workload.',
                uncertainty='Paired influence, summed ligand connectivity and protein variance terms.',
                hash_rule='UTF-8 bytes after LF newline normalization, SHA-256.',
                sources={p: digest(root / p) for p in TABLES},
                table_sha256=sha256(data.encode('utf-8')).hexdigest())
    return data, card


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('source', type=Path)
    cli.add_argument('--out', type=Path, default=BASE)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    data, card = prepare(args.source)
    output = args.out / 'plot_data.tsv'
    manifest = args.out / 'sources.json'
    if args.write:
        args.out.mkdir(exist_ok=True, parents=True)
        if output.exists() or manifest.exists():
            raise FileExistsError('Use a fresh output folder.')
        output.write_text(data, encoding='utf-8', newline='\n')
        manifest.write_text(json.dumps(card, sort_keys=True, indent=2) + '\n', encoding='utf-8', newline='\n')
    assert text(output) == data
    assert json.loads(text(manifest)) == card
    print('Verified five matched ablations, eight paired effects and three equal-workload counts.')
