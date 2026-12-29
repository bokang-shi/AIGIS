"""Reconstruct and verify the frozen prospective decisions and retrospective aggregate tables."""

import argparse
import os
from pathlib import Path

import opportunity22 as O

c = O.c


def run(action):
    assert __debug__ and 'F5_REVIEW' not in os.environ
    spec = c.read(c.HERE / 'opportunity_sources.json')
    for file, digest in spec['files'].items():
        assert file == Path(file).name and c.digest(c.HERE / file) == digest
    if action == 'sources':
        print('Verified', len(spec['files']), 'source items')
        return
    pin = c.digest(O.ROOT / 'lock.json')
    record, _ = O.check(pin)
    assert all(record[k] == v for k, v in spec['replay'].items())
    print('Verified', len(record['vectors']), 'opportunity arrays and all eligibility controls', pin)
    if action == 'tables':
        reports = O.ROOT / 'public'
        local = c.read(reports / 'manifest.json')
        assert local['lock'] == pin and local['source'] == c.digest(c.HERE / 'review_opportunity22.py')
        assert local['files'] == spec['tables']
        for name, entry in local['files'].items():
            assert name == Path(name).name and name.endswith('.tsv')
            assert c.digest(reports / name) == entry['sha256']
        print('Verified', sum(r['rows'] for r in local['files'].values()), 'table rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['sources', 'scores', 'tables'])
    with O.L.a.train.threadpool_limits(1):
        run(p.parse_args().action)
