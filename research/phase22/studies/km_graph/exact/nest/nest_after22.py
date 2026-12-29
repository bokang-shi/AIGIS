"""Resolve immutable forecast pins after a successfully completed scheduled fit."""

from pathlib import Path
import argparse, hashlib, os, re, sys


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def resolve(root, label, release, job):
    assert __debug__ and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,11}', label)
    assert re.fullmatch('[a-f0-9]{16}', release) and re.fullmatch(r'[0-9]+\.[A-Za-z0-9_.-]+', job)
    ref = root / 'receipts'
    assert (ref / (label + '.job')).read_text().split() == [job, release, label]
    assert (ref / (label + '.1.done')).read_text().split()[:2] == [release, job]
    log = root / 'logs' / (label + '.' + job + '.log')
    text = log.read_text().splitlines()
    assert text[0].split()[:5] == ['BEGIN', label, '1', job, release]
    assert text[-1].split()[:5] == ['END', label, '1', job, 'rc=0']
    known = []
    for tag in ('bindingdb', 'biosnap'):
        matching = [line.split() for line in text if line.split()[1:3] == ['Closed', tag]]
        assert len(matching) == 1 and len(matching[0]) == 4
        path = root / 'results/km_graph/nestA' / tag / 'issued.json'
        assert digest(path) == matching[0][3]
        known.append(matching[0][3])
    return known


def main():
    p = argparse.ArgumentParser()
    for k in ('label', 'release', 'job', 'bindingdb', 'biosnap', 'report_bindingdb', 'report_biosnap'):
        p.add_argument(k)
    a = p.parse_args()
    pins = resolve(Path(os.environ['XXII']), a.label, a.release, a.job)
    print('Authenticated both dependent forecast ledgers', *pins, flush=True)
    import nest_jobs22

    sys.argv = [
        sys.argv[0],
        'read',
        a.bindingdb,
        a.biosnap,
        '--fits',
        *pins,
        '--reference',
        a.report_bindingdb,
        a.report_biosnap,
    ]
    nest_jobs22.run()


if __name__ == '__main__':
    main()
