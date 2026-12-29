"""Reproduce the split-vote sensitivity from role-level count summaries."""

import csv, io
from pathlib import Path


def table(root):
    rows = []
    for tag in ('bindingdb', 'biosnap'):
        with (root / tag / 'concordance.tsv').open(encoding='utf8', newline='') as fp:
            data = list(csv.DictReader(fp, delimiter='\t'))
        for mode in ('response_history', 'ordinal_history', 'response_shuffle'):
            for scope in ('drug', 'protein', 'neither'):
                found = [r for r in data if r['mode'] == mode and r['scope'] == scope]
                assert len(found) == 9
                count = sum(int(x['pairs']) for x in found)
                untied = [r for r in found if r['left'] != 'tie' and r['right'] != 'tie']
                for kind in ('consistent', 'divided'):
                    choices = [r for r in untied if (r['left'] == r['right']) == (kind == 'consistent')]
                    assert len(choices) == 2
                    n = sum(int(x['pairs']) for x in choices)
                    assert n > 0
                    votes = [sum(int(x['pairs']) for x in choices if x[k] == 'correct') for k in ('left', 'right')]
                    assert votes[0] == votes[1] if kind == 'consistent' else sum(votes) == n
                    reference = sum(int(x['anchor_correct']) + 0.5 * int(x['anchor_tie']) for x in choices)
                    assert reference <= n
                    rows.append(
                        dict(
                            panel=tag,
                            mode=mode,
                            scope=scope,
                            comparison=kind,
                            all_pairs=count,
                            decisions=n,
                            coverage=n / count,
                            left_correct=votes[0],
                            right_correct=votes[1],
                            anchor_correct=reference,
                            left=votes[0] / n,
                            right=votes[1] / n,
                            anchor=reference / n,
                        )
                    )
    assert len(rows) == 36
    buff = io.StringIO()
    out = csv.DictWriter(buff, list(rows[0]), delimiter='\t', lineterminator='\n')
    out.writeheader()
    for row in rows:
        out.writerow({k: format(v, '.12f') if isinstance(v, float) else v for k, v in row.items()})
    return buff.getvalue().encode('utf8')


if __name__ == '__main__':
    import sys

    root = Path(sys.argv[1])
    assert table(root) == (root / 'agreement.tsv').read_bytes()
    print('Verified 36 count partitions')
