"""Historical measured-pair ledgers for the expanded retrospective bank.

Each independent chemical component is counted at most once in each
measured contingency table. B-only records contribute no inferred sign.
C/P and W channels keep their historical response semantics separate.
"""
from extended_labels22 import *
from scipy.sparse import csr_matrix
from scipy.special import expit,logit
PAIRS=EXPAND/'contingencies'
TABLES=('both_active','first_active','second_active','both_weak')
FAMILIES=('cp','w')
def history(scope,p=None):
    if p is None:p=assemble()
    d,keep=collapse(scope)
    info=file(EXPAND/(scope+'.json'))
    assert d.receipt==info['mask']and info['selected']==sig(keep)
    for key,h in info['fields'].items():assert sig(getattr(p,key))==h
    axis=roster()['eligible']
    permit=np.zeros(len(p.source),bool);permit[keep]=True
    guards=[(p.source==0)&permit,(p.source>0)&permit]
    assert not np.intersect1d(d.component[guards[0]],d.component[guards[1]]).size
    record=PAIRS/(scope+'.npz')
    data={};inventory={}
    for condition,name in zip(guards,FAMILIES):
        samples=condition[p.i]&(p.y!=0);key=p.i[samples];t=axis[p.t[samples]]
        y=p.y[samples]
        def compute(mask):
            text=csr_matrix((np.ones(mask.sum(),'i4'),(key[mask],t[mask])),shape=(len(condition),P))
            assert text.nnz==mask.sum()and text.max()==1
            return text
        ap,wp=compute(y>0),compute(y<0)
        plus=ap.T@ap;both=wp.T@wp;diff=ap.T@wp
        targets=(plus+both+diff+diff.T).tocoo()
        idx=targets.row.astype('i8')*P+targets.col
        order=np.argsort(idx)
        left,right=targets.row[order],targets.col[order]
        data[name+'_address']=idx[order].astype('i4')
        data[name+'_table']=np.column_stack([np.asarray(a[left,right]).ravel()for a in (plus,diff,diff.T.tocsr(),both)]).astype('i4')
        data[name+'_positive']=plus.diagonal().astype('i4')
        data[name+'_weak']=both.diagonal().astype('i4')
        assert data[name+'_positive'].sum()==(y>0).sum()and data[name+'_weak'].sum()==(y<0).sum()
        assert not diff.diagonal().any()
        inventory[name]=dict(ligands=len(np.unique(key)),active=int((y>0).sum()),weak=int((y<0).sum()),
                    addresses=len(idx),discordances=int(diff.sum()),shared=int((plus.sum()-ap.nnz)//2))
        log(scope,name,inventory[name])
    npz(record,**data)
    report(record.with_suffix('.json'),dict(code=sha(Path(__file__)),scope=scope,inventory=inventory,
         custody=d.receipt,selection=sha(EXPAND/(scope+'.json')),labels=sha(HERE/'extended_labels22.py'),
         output=sha(record),fields=list(TABLES)))
def ledger(scope='disjoint'):
    path=PAIRS/(scope+'.npz');note=file(path.with_suffix('.json'))
    assert note['code']==sha(Path(__file__))and note['labels']==sha(HERE/'extended_labels22.py')
    assert note['selection']==sha(EXPAND/(scope+'.json'))
    data=read(check(path,note['output']))
    rec=NS()
    rec.digest=sha(path.with_suffix('.json'))
    for name in FAMILIES:
        x=NS(**{k.split('_',1)[1]:v for k,v in data.items()if k.startswith(name+'_')})
        x.logits=np.log((x.positive.astype('f')+2.)/(x.weak.astype('f')+2.))
        setattr(rec,name,x)
    return rec
def cell(d,t,u):
    key=t.astype('i8')*P+u
    j=np.searchsorted(d.address,key).clip(max=len(d.address)-1)
    return np.moveaxis(np.where((d.address[j]==key)[...,None],d.table[j],0),-1,0)
if __name__=='__main__':
    data=assemble()
    for k in ('disjoint','series'):history(k,data)
