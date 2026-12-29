"""Seal the two supplied lists, independent of every assay-test address."""
from extended_offer22 import *
def issue():
    z=roster();q=np.flatnonzero(z['safe']).astype('i4')
    p=packets(q)
    path=OUT/'retrospective/menus/lists.npz'
    controls={}
    for k,v in p.items():
        checkorder(v[q],z['eligible'])
        controls[k]=sig(v)
    targets=np.stack([p[k][q]for k in ('ind','joint')],1).astype('i2')
    npz(path,q=q,axis=z['eligible'],target=targets,fold=z['fold'][q])
    note=dict(script=sha(Path(__file__)),release=sha(HERE/'extended_offer22.py'),
             parent=controls,queries=sig(q),targets=sig(targets),request=sha(path))
    report(path.with_suffix('.json'),note)
    print(path.stat().st_size,note)
if __name__=='__main__':issue()
