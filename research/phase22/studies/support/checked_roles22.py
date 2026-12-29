"""Harmonise a descriptive column in retrospective yield tables without touching any measurements."""

import csv
from pathlib import Path
import io


def canonical(folder):
    # Historical group packets reuse the direct-study writer for matched.tsv. It assigns its fallback
    # descriptive role to unfamiliar methods. Use the study's own role in metrics.tsv for publication.
    def read(name):
        with (folder / name).open(encoding='utf8', newline='') as f:
            return list(csv.reader(f, delimiter='\t'))

    labels = read('metrics.tsv')
    tag = {row[labels[0].index('method')]: row[labels[0].index('role')] for row in labels[1:]}
    previous = read('matched.tsv')
    out = io.StringIO(newline='')
    sink = csv.writer(out, delimiter='\t', lineterminator='\n')
    keys = previous[0]
    sink.writerow(keys)
    field = keys.index('role')
    edits = 0
    for row in previous[1:]:
        expected = tag[row[keys.index('method')]]
        edits += int(row[field] != expected)
        new = [*row]
        new[field] = expected
        assert row[:field] == new[:field] and row[field + 1 :] == new[field + 1 :]
        sink.writerow(new)
    return out.getvalue().encode(), edits


if __name__ == '__main__':
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument('replay_public_directory', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    content, changes = canonical(args.replay_public_directory)
    with args.output.open('xb') as stream:
        stream.write(content)
    print('Role labels normalised', changes)
