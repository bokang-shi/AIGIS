"""Assess one fixed gate's ability to locate broad reporting profiles after grading."""

import numpy as np
import guard_profiles22 as g

d = g.d
DEST = d.OUTPUT / 'guard_review'
GRADE = d.sha(DEST/'receipt.json')


def run():
    assert __debug__ and not (DEST / 'explain.json').exists()
    checked = d.get(d.guard(DEST / 'receipt.json', GRADE))
    d.guard(g.DECISION / 'lock.json', checked['lock'])
    g.verify()
    for name, pin in checked['files'].items():
        d.guard(DEST / name, pin)
    table = []
    for stage in (d.FIT, d.APPLY):
        nets = [d.forecast(stage, k) for k in g.HEADS]
        count, eligible = g.gate(nets)
        if stage == d.FIT:
            total = d.panel(stage).total
        else:
            import review22 as reader

            truth, _, _, _, pins = reader.opening()
            assert pins == checked['panels']
            total = np.array([len(q) for q in truth])
        broad = total >= 5
        assert sum(eligible) == (2235 if stage == d.FIT else 20)
        for name, mask in [('yes', eligible), ('no', ~eligible), *[(str(k), count == k) for k in range(5)]]:
            table.append(
                dict(
                    stage=stage,
                    gate=name,
                    molecules=int(mask.sum()),
                    singleton=int(((total == 1) & mask).sum()),
                    broad=int((broad & mask).sum()),
                    prevalence=float(broad[mask].mean()),
                    coverage=float(mask[broad].mean()),
                )
            )
    d.old.tab(DEST / 'diagnosis.tsv', table)
    d.old.js(
        DEST / 'explain.json',
        dict(grade=GRADE, reader=d.sha(d.HERE / 'explain_guard22.py'), result=d.sha(DEST / 'diagnosis.tsv')),
    )
    print('Signed', d.sha(DEST / 'explain.json'))


if __name__ == '__main__':
    with d.old.threadpool_limits(1):
        run()
