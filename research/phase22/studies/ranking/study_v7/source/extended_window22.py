"""Blind list of every measured later interaction under the existing identity veto.

Names, assay values, positive and weak labels stay outside model inference.
Sorted unique keys include every measured eligible molecule and receptor,
including those outside all previous predicted lists.
"""
from vault import *
from types import SimpleNamespace as NS
TESTS=OUT/'retrospective/selectivity'
def freeze():
    y=read(check(EARLY/'bank_later.npz',OBS),'pos','neg','ok','groups','fold')
    orders=roster()
    eq(orders['fold'],y['fold']);eq(orders['groups'],y['groups'])
    eq(orders['eligible'],np.flatnonzero(y['ok']))
    address=np.sort(np.concatenate([y['pos'],y['neg']]).astype('i8'))
    assert np.all(np.diff(address)>0)
    assert np.isin(address%P,orders['eligible']).all()
    address=address[orders['safe'][address//P]]
    assert len(address)==31224
    x=TESTS/'keys.npz'
    npz(x,address=address)
    report(x.with_suffix('.json'),dict(code=sha(Path(__file__)),input=OBS,controls=SLATES,packet=sha(x),
          receptors=sig(orders['eligible']),keys=sig(address),rows=len(address),ligands=len(np.unique(address//P))))
    log('blind',sha(x),len(address),len(np.unique(address//P)))
def questions():
    p=TESTS/'keys.json';m=file(p)
    assert m['code']==sha(Path(__file__)) and m['input']==OBS and m['controls']==SLATES
    z=roster();axis=z['eligible'];q=np.flatnonzero(z['safe'])
    address=read(check(p.with_suffix('.npz'),m['packet']))['address']
    assert sig(address)==m['keys'] and len(address)==m['rows']
    row=np.searchsorted(q,address//P);col=np.searchsorted(axis,address%P)
    eq(q[row]*P+axis[col],address)
    return NS(keys=address,row=row,col=col,q=q,axis=axis,doc=sha(p))
if __name__=='__main__':freeze()
