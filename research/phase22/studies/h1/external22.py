"""Build an outcome-free comparison of independently issued top tens.

Only use historical public ranks, alias groups and order receipts. Keep the
grouped identities as opaque indices. The ConPLex list is incomplete on this
population and does not enter the primary common-supply comparison.
"""
import json,hashlib,os
from pathlib import Path
import numpy as np
import pandas as pd
from sibling22 import PINS,SOURCE,N,T,OUT,sha
ROOT=Path(os.environ['XIX']).parent
HERE=ROOT/'phase13_2026-12-18/competition/outputs/ppb36'
EARLIER=ROOT/'phase19_2026-12-26/results/competition/endpoints/verified.json'
SEAL='bcf3fc5cdc991c8de87436a3307fd1308f391d314dbcc3d26ac1f3e3bbe1d075'
ISSUE='ee1c60646073a90049a4728492d909821c45584cf1d7664622e420498a7d50ec'
def main():
    assert sha(EARLIER)==SEAL
    basis=json.loads(EARLIER.read_bytes())['data']
    files={}
    def use(s):
        f=HERE/s
        key=f.relative_to(ROOT).as_posix()
        assert sha(f)==basis[key]
        files[s]=basis[key]
        return f
    fp=SOURCE/'public.npz'
    assert sha(fp)==PINS[fp]
    with np.load(fp)as z:
        anchor=z['q'];orders=z['order'];pool=z['names'].tolist();axis=z['allowed']
        x=z['x'][:,0].copy();clear=z['no_fp']&~z['guard']
    methods={k:orders[:,pool.index(k)]for k in ['risk14','balanced','XIX_measured','XIX_recovery']}
    card=OUT/'signA/order.json';assert sha(card)==ISSUE
    p=card.with_suffix('.npz')
    assert sha(p)==json.loads(card.read_bytes())['sha']
    with np.load(p)as z:
        for name in ['certain','credible','no_response']:
            key='hybrid_'+name+'_selective'
            a=methods['risk14'].copy()
            a[z[key+'__rows']]=z[key]
            methods[key]=a
    df=pd.read_table(use('axes.tsv'))
    np.testing.assert_array_equal(axis,df.both)
    # The vocabulary is needed only as a crosswalk. Do not load truth indices.
    with np.load(use('analysis/truth.npz'))as z:vocab=z['vocab']
    loc=pd.Index([int(s[6:])for s in df.target]).get_indexer(vocab)
    for name in ['ppb3_mean','ppb3_max','ppb4_max']:
        with np.load(use(f'analysis/lists/shared_{name}.npz'))as z:
            rank=z['rank'][anchor,:10]
            assert (rank>=0).all()
        methods[name]=loc[rank]
    with np.load(use('analysis/input.npz'))as z:
        sc=z['sc'][anchor];parent=z['parent'][anchor]
    assert (parent!=b'').all()
    blank=sc==b''
    sc=sc.astype('S32');sc[blank]=np.char.add(b'P_',parent[blank])
    groups=np.unique(sc,return_inverse=True)[1].ravel()
    # Merge the connectivity and primary fingerprint equivalence relations.
    owners=np.arange(N)
    for address in [parent,x.view('V256').ravel()]:
        _,f,inv=np.unique(address,return_index=True,return_inverse=True)
        first=f[inv.ravel()]
        def root(k):
            while owners[k]!=k:
                owners[k]=owners[owners[k]];k=owners[k]
            return k
        for i in np.flatnonzero(first!=np.arange(N)):
            a,b=root(i),root(first[i]);owners[max(a,b)]=min(a,b)
    owners=np.array([root(i)for i in range(N)])
    multi=np.bincount(owners)[owners]>1
    assert np.unique(owners).size<=107849
    orders=np.stack(list(methods.values()),1)
    assert orders.shape==(N,10,10)
    assert orders.min()>=0 and orders.max()<T and axis[orders].all()
    assert np.all(np.diff(np.sort(orders,axis=2),axis=2)>0)
    f=OUT/'externalA'
    f.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f/'menus.npz',names=np.asarray(list(methods)),orders=orders.astype('i2'),
               owner=owners.astype('i4'),clean=clear,scaffold=groups.astype('i4'))
    card=dict(version=ISSUE,inputs=files,hash=sha(f/'menus.npz'),public=sha(fp),methods=list(methods),n=N,
              approved=int(clear.sum()),owners=int(len(np.unique(owners))),multi=int(multi.sum()),
              scaffold_count=len(np.unique(groups)),estimator=sha(Path(__file__)),receiving_outcomes=False)
    (f/'menus.json').write_text(json.dumps(card,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    print('PREPARED',sha(f/'menus.json'),card['hash'],(f/'menus.npz').stat().st_size,card['approved'],card['owners'])
if __name__=='__main__':main()
