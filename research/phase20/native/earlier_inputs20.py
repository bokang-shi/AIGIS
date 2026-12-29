"""Raw structural census on the earlier original clock only.

Only molecule, registration and fold fields from the earlier manifest are
allowed here. The history sign bits come from the strictly earlier mask.
No retrospective response from the receiver molecules enters this worker.
"""
from pathlib import Path
import argparse, json, os, time
import numpy as np

from contract20 import check, sha, need, durable
from carrier20 import Carriers, c, census, chemistry, hash_rows, destination, STATIC

EARLY = 'e9792b6a0bf496880d3b60713ca945acb5bd00f3b95ca232be33d728770dd840'
PRIOR = '474a5fb1ad5b0ca79a43e068ec5a3aaeb94d4f709a4158d62caa3490e5e52c2c'
IDENTITY = 'cb122727977864c73d78c0812e3a78efac2c945cd05c8ab5121da224b76a750c'
LIBRARY = '704d05c2a4bf3fa99a32d88b5df2e0bd29af93a9d58e5a83531015c3e239ae35'
FOLDS = (876, 882, 880, 880)
N = 3518
START = 18324
PROFILES = ('address', 'ptr', 'target', 'roles', 'eligible')
RECEIVERS = ('q', 'fold', 'eligible', 'fp')


def earlier():
    return check(c.OLDIN/'profiles/early_inputs.npz', EARLY)


def aliases():
    return check(c.LOCAL/'profiles/identity.npz', IDENTITY)


def fields():
    """Explicitly avoid the legacy proposal and score members of both NPZs."""
    path = Path(os.environ['XVIII'])/'inputs/fixed/prior_earlier.npz'
    a = c.read(check(path, PRIOR), 'sm', 'fp', 'fold', 'groups', 'cluster', 'clean', 'ok')
    q = c.read(earlier(), *RECEIVERS)
    owner = c.read(aliases(), 'safe', 'fold', 'eligible')
    p = q['q'] - START
    c.eq(np.flatnonzero(a['clean']), p)
    c.eq(np.bincount(q['fold']), FOLDS)
    c.eq(np.flatnonzero(a['ok']), q['eligible'])
    c.eq(a['fold'][p], q['fold'])
    c.eq(a['fp'][p], q['fp'])
    c.eq(owner['fold'][q['q']], q['fold'])
    c.eq(owner['eligible'], q['eligible'])
    c.eq(owner['safe'][START:], a['clean'])
    need(a['sm'].shape == (3532,) and len(p) == N, 'Different earlier cohort')
    raw = a['sm'][p].astype(str)
    primary = hash_rows(np.ascontiguousarray(q['fp'][:, 0]))
    for group in [a['groups'][p], a['cluster'][p], primary]:
        for k in range(4):
            keep = q['fold'] == k
            need(not np.isin(group[keep], group[~keep]).any(), 'Group or identity crosses roles')
    return dict(q, words=raw.tolist(), clear=a['clean'][p], groups=a['groups'][p],
                cluster=a['cluster'][p])


class EarlierBank(Carriers):
    """Only the historical profile, signed role and identity-veto inputs."""

    def __init__(self, threads):
        need(1 <= threads <= 64 and c.code(STATIC) == STATIC, 'Unexpected historical census')
        check(Path(__file__).with_name('carrier20.py'), LIBRARY, lf=True)
        data = c.read(earlier(), *PROFILES)
        a = data['address']
        owner = c.read(aliases(), 'early', 'veto')
        need(len(a) == len(np.unique(a)) == 794027 and a.min() >= 0 and a.max() < 1401655,
             'Invalid historical addresses')
        need(owner['early'][a].all() and not owner['veto'][a].any(), 'Wrong donor clock or alias')
        need(len(data['target']) == len(data['roles']) == 1428889 and
             np.all((data['roles'] > 0) & (data['roles'] < 128)), 'Invalid historical role code')
        self.threads = threads
        self.eligible = data['eligible']
        need(len(self.eligible) == 2117 and (np.diff(self.eligible) > 0).all(), 'Wrong receiver axis')
        self.sc = census.Scanner()
        self.info = self.sc.bind(data, census.bank(a), threads)
        self.primary = hash_rows(np.ascontiguousarray(self.sc.z[:, 0]))
        c.eq(self.primary, np.unique(self.primary))
        r = data['roles']
        self.components = dict(representatives=len(a), cells=len(r),
            representative_in_cp=int((a < census.CP).sum()),
            source_cells=[int(((r & (1 << b)) != 0).sum()) for b in range(7)],
            all_signed_conflicted=int(((r & 5 != 0) & (r & 10 != 0)).sum()),
            assignment=self.info.stats['assignment'], primary=c.sig(self.primary))


def scan(pilot):
    out = destination()
    start = time.monotonic()
    q = fields()
    c.log('Registered', N, *FOLDS)
    fp = chemistry(q['words'])
    different = np.any(fp != q['fp'], axis=2).sum(0).tolist()
    durable(out/'molecules.json', dict(different=different, queries=N, columns=5, fp=c.sig(fp)))
    need(different[0] == 0, 'Primary representation mismatch')
    worker = EarlierBank(c.THREADS)
    c.eq(worker.eligible, q['eligible'])
    need(worker.permitted(fp, q['clear']).all(), 'Unclear earlier receiver')
    need(not worker.permitted(worker.sc.z[:3], np.ones(3, bool)).any(), 'Primary veto inactive')
    need(not worker.permitted(fp[:3], np.zeros(3, bool)).any(), 'External veto inactive')
    c.log('Bank', worker.components, different)
    idx = np.array([8, 3, 1, 0, 3, 2, 17])
    repeated = worker.scan(fp[idx], q['clear'][idx], 1)
    steps = 4*c.THREADS
    total = 24 if pilot else N
    need(steps >= 24, 'Use at least six CPU cores')
    tag = dict(pilot=pilot, n=total, fields=list(PROFILES), bank=worker.components, clock='earlier',
               inputs=EARLY, keys=PRIOR, alias=IDENTITY, script=sha(__file__), source=LIBRARY,
               folds=list(FOLDS), solver=STATIC, masks=census.SIGNED, labels=0, untouched=14,
               threads=c.THREADS, primary=c.sig(fp[:, 0]), packed=c.sig(fp), different=different,
               rows=c.sig(q['q']), axis=c.sig(q['eligible']), groups=c.sig(q['groups']),
               cluster=c.sig(q['cluster']), assignment=c.sig(q['fold']), candidates=2117)
    if not pilot:
        root = Path(os.environ['SCR'])/'native'/os.environ['REL']/os.environ['PBS_JOBID']
        root.mkdir(parents=True, exist_ok=False)
        dst = root/'earlier.npy'
        data = np.lib.format.open_memmap(dst, mode='w+', dtype='f2', shape=(N, 2117, 12, 11))
    for i in range(0, total, steps):
        sl = slice(i, min(total, i+steps))
        z = worker.scan(fp[sl], q['clear'][sl])
        if i == 0:
            c.eq(repeated, z[idx])
            c.eq(z[:1], worker.scan(fp[:1], q['clear'][:1], 1))
            tag.update(first=c.sig(z[:16]), singleton=c.sig(z[:1]), repeated=c.sig(repeated))
        if not pilot:
            data[sl] = z
        if i % (steps*4) == 0:
            c.log('Scan', i+len(z), time.monotonic()-start)
    if not pilot:
        data.flush()
        del data
        tag.update(array=sha(dst), cells=N*2117, storage='ephemeral', job=os.environ['PBS_JOBID'],
                   release=os.environ['REL'])
    tag['seconds'] = time.monotonic()-start
    durable(out/'summary.json', tag)
    c.log('PASS', sha(out/'summary.json'), tag['seconds'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true')
    scan(p.parse_args().pilot)

