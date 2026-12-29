"""Historical dose-pair teaching set. Public source, same D identity and document exclusions.

The 573-row receptor competition order is a pinned projection of the
approved query registry. No outcome field from that registry is read.
"""
from pathlib import Path
import sys,os,csv,hashlib,json,re,time
import numpy as np
import response_design19 as h
from percent22 import ROOT
CARD='2ae95ffb635c3e1cff6b6a280cc84886333fd121de74d4c212204672fdf8baff'
ID='f955bdf660fac249c910a878d8c65862a8c4c1694cacf884fc007f03214d6797'
FP='a642c8744957786827fabaca65bb2b367814b20542c68d4b0c3592cd2c9e16ac'
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def index():
    p=h.M/'matched.tsv'
    assert h.sha(p)=='acdd81114045ce3c259a9010c9ac27c6c9a78ba7d48120b34f8d302248f1509d'
    with p.open('rt',encoding='utf-8-sig')as f:
        names=f.readline().rstrip().split('\t')
        pos=[names.index(k)for k in ('multiplicity','q','qx')]
        rows=[[int(cols[i])for i in pos]for line in f for cols in [line.rstrip().split('\t')]if cols[pos[0]]=='1']
    assert len(rows)==593
    pins=h.M/'atlas/join.npz'
    assert h.sha(pins)==h.FILES[pins]
    with np.load(pins)as z:pick=z['query']
    q=np.array([r[1]for r in rows],'<i4')[pick]
    if digest(q)!=ID:
        with p.open('rt',encoding='utf-8-sig')as f:
            next(f)
            ids=np.asarray([int(line.split('\t')[pos[1]])for line in f],'<i4')
        q=ids[np.array([r[2]for r in rows])[pick]]
    assert digest(q)==ID
    x=h.test()[q]
    assert digest(x)==FP
    return q,x

def dose(assays):
    kind={}
    for row in h.stream('assays',{0:'assay_id',2:'description',12:'tid'}):
        j=int(row[0])
        if j not in assays:continue
        r=re.search(rb' at (1|10)uM relative to control',row[2])
        if not r:print('dose missing',j,row[2][:135],flush=True)
        assert r
        kind[j]=int(r.group(1))==10
    assert set(kind)==assays
    return kind

def main():
    packet=ROOT/'percent.npz'
    assert h.sha(ROOT/'manifest.json')==CARD
    record=json.loads((ROOT/'manifest.json').read_bytes())
    assert h.sha(packet)==record['percent'] and record['historical']==h.KEY
    a=h.get_rows(False)
    with np.load(packet)as z:raw=z['records'];y=z['response'];strict=z['novel']
    assert len(raw)==129871
    q,query=index()
    ids,m=np.unique(raw[:,0],return_inverse=True)
    rows=np.flatnonzero(raw[:,2]==1)
    assert np.array_equal(np.unique(raw[rows,5]),[67108])and (raw[rows,3]==0).all()
    assays=set(raw[rows,6].tolist())
    series=dose(assays)
    levels=np.full(len(raw),-1,'i1')
    levels[rows]=[int(series[i])for i in raw[rows,6]]
    mol,qi=np.unique(m[rows],return_inverse=True)
    targets,ti=np.unique(raw[rows,1],return_inverse=True)
    assert len(mol)==135 and len(targets)==215
    shape=(len(mol),len(targets),2)
    count=np.zeros(shape,'i2');sums=np.zeros(shape,'d')
    ix=(qi.ravel(),ti.ravel(),levels[rows])
    np.add.at(count,ix,1);np.add.at(sums,ix,y[rows])
    assert count.min()>=0 and (count==0).sum()<15
    avg=sums/count.clip(1)
    a1=avg[:,:,0];b1=avg[:,:,1]
    good=(count.min(2)>0)
    print('PAIRED',len(mol),len(targets),len(assays),good.sum(),(b1[good]>a1[good]).mean(),np.median(b1[good]-a1[good]),flush=True)
    x,origin=h.fingerprint(ids)
    assert len(x)==26581
    with np.load(h.D/'index.npz')as z:groups=z['groups'][ids]
    output=ROOT/'blocks.npz'
    h.save(output,query=query,x=x,groups=groups,ids=ids,targets=targets,mol=mol,mean=avg,count=count,
        dose=levels,m=m.ravel(),t=raw[:,1],doc=raw[:,5],k=raw[:,3],assay=raw[:,6],percent=y,novel=strict,
        sequence=a.bio['sequence'],biology=a.bio['biology'],decoy=a.bio['decoy'],no_cavity=a.bio['no_cavity'])
    manifest=dict(historical=CARD,summary=record['summary'],code=h.sha(Path(__file__)),axis=h.AXES,identities=ID,query=FP,
        sources=origin,digest=h.sha(output),assay_count=len(assays),measured_pairs=int(good.sum()),higher_fraction=float((b1[good]>a1[good]).mean()),
        dose_changes=np.percentile(b1[good]-a1[good],[5,25,50,75,95]).tolist(),outcomes=False)
    h.note(ROOT/'blocks.json',manifest)
    print('BANK',h.sha(output),h.sha(ROOT/'blocks.json'),flush=True)
if __name__=='__main__':main()
