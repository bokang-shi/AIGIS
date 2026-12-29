"""Additional D history with documented endpoint orientation.

Read the same published archive on exactly the historical non-approved D
identity list. Verify the same document and target exclusions by reconstructing
all prior quantitative rows. The new percentage rows are a separate modality.
Only the rank and sign of a response within its source can inform a model.
"""
from pathlib import Path
import os,json,sys
import numpy as np
import response_source19 as a
from collections import Counter
from array import array
ROOT=Path(os.environ['XXII'])/'inputs/response/percent'
TRAIN='0fdd6016c14b13abc82d5cb36fefad7d93fe46a2eccd6638504d680a408e72b7'

def registry():
    for p,h in a.FILES.items():assert a.sha(p)==h,p.name
    assert a.sha(a.CARD)==TRAIN
    meta=json.loads(a.CARD.read_bytes())
    assert a.sha(a.DATA)==meta['file'] and meta['verified_connectivity']
    skip=a.docs()
    assert len(skip)==meta['comparison_docs_excluded']
    ids=np.load(a.D/'index.npz')['lig']
    assert len(ids)==a.N and len(np.unique(ids))==a.N
    allowed={b'CHEMBL'+str(v).encode():j for j,v in enumerate(ids)}
    mol={r[0]:allowed[r[2]]for r in a.stream('molecule_dictionary',{0:'molregno',2:'chembl_id'})if r[2]in allowed}
    assert len(mol)==a.N
    targets=a.axis();ax={b'CHEMBL'+str(v).encode():j for j,v in enumerate(targets)}
    t={r[0]:ax[r[5]]for r in a.stream('target_dictionary',{0:'tid',1:'target_type',3:'tax_id',5:'chembl_id'})
        if r[1]==b'SINGLE PROTEIN'and r[3]==b'9606'and r[5]in ax}
    assert len(t)==a.T
    assays={r[0]:(t[r[12]],int(r[3]==b'F'))for r in a.stream('assays',{0:'assay_id',3:'assay_type',12:'tid',14:'confidence_score'})
        if r[14]==b'9' and r[12]in t and r[3]in (b'B',b'F')}
    a.say('REGISTRY',len(mol),len(t),len(assays),len(skip))
    return mol,assays,skip

def main():
    mol,assays,skip=registry()
    count=Counter();new=array('i');y=array('d')
    old=array('i');v=array('d')
    props={b'inhibition':0,b'residual activity':1}
    valid={b'\\N',b'Manually validated',b''}
    for r in a.stream('activities',{0:'activity_id',1:'assay_id',2:'doc_id',4:'molregno',5:'standard_relation',6:'standard_value',
            7:'standard_units',8:'standard_flag',9:'standard_type',11:'data_validity_comment',12:'potential_duplicate'}):
        if r[4] not in mol or r[1] not in assays or r[2] in skip or not r[2].isdigit():continue
        if r[11]not in valid or r[12]==b'1'or r[6]==b'\\N' or r[5] not in a.CODE:continue
        if r[7]==b'nM'and r[9]in a.FAMILY and r[8]==b'1':
            val=float(r[6])
            if not (0<val<1.e20):continue
            t,k=assays[r[1]]
            old.extend((mol[r[4]],t,a.FAMILY.index(r[9]),k,a.CODE.index(r[5]),int(r[2]),int(r[1]),int(r[0])))
            v.append(val)
        elif r[7]==b'%':
            kind=r[9].lower().strip()
            count[(kind.decode(errors='replace'),r[8].decode(),r[5].decode())]+=1
            if kind not in props or r[5]!=b'=':continue
            val=float(r[6])
            if not (-100.<=val<=200.):continue
            t,k=assays[r[1]]
            new.extend((mol[r[4]],t,props[kind],k,int(r[8]==b'1'),int(r[2]),int(r[1]),int(r[0])))
            y.append(val if kind==b'inhibition'else 100.-val)
    del mol,assays
    x=np.frombuffer(old,dtype='i4').reshape(-1,8);v=np.frombuffer(v,dtype='d')
    h=np.lexsort((x[:,7],x[:,5],x[:,2],x[:,1],x[:,0]))
    with np.load(a.DATA)as z:
        assert np.array_equal(x[h],z['records'])and np.array_equal(v[h],z['nm'])
        novel=z['novel']
    a.say('AUDIT',len(x),count.most_common(10))
    x=np.frombuffer(new,dtype='i4').reshape(-1,8);y=np.frombuffer(y,dtype='d')
    assert np.isfinite(y).all() and len(y)==len(x)
    assert not np.intersect1d(x[:,5],np.array([int(b)for b in skip if b.isdigit()])).size
    h=np.lexsort((x[:,7],x[:,5],x[:,2],x[:,1],x[:,0]))
    packet=ROOT/'percent.npz'
    a.save(packet,records=x[h],response=y[h],novel=novel[x[h,0]])
    summary=[]
    for source in [0,1]:
        for kind in [0,1]:
            for flag in [0,1]:
                use=(x[:,2]==source)&(x[:,3]==kind)&(x[:,4]==flag)
                q=x[use]
                summary.append(dict(origin=['inhibition','residual'][source],assay=['binding','functional'][kind],standard=flag,
                    n=int(use.sum()),molecules=len(np.unique(q[:,0])),proteins=len(np.unique(q[:,1])),papers=len(np.unique(q[:,5])),
                    reports=int((y[use]>=65).sum()),weak=int((y[use]<=25).sum())))
    a.note(ROOT/'manifest.json',dict(historical=TRAIN,quantitative_recovered=639648,source=a.sha(Path(__file__)),
        percent=a.sha(packet),summary=summary,held_documents_removed=len(skip),issued_axis=a.sha(a.M/'atlas/join.npz')))
    a.say('DONE',len(x),len(np.unique(x[:,0])),len(np.unique(x[:,1])),a.sha(packet))

if __name__=='__main__':main()
