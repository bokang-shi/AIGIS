"""Repeat chemical alias checks on every secondary contributor, not just representatives."""
from extended_identity22 import *
import sqlite3
D=OUT/'retrospective/inspection'
SQL='56194329353eb6e953543643f37db9c9bdfa6920a3668619bd893ae5b6736c5c'
INDEX='83ada4975dfb604728d1b50712407afc8afc59f6d1623839e784e1167ac9633b'
BADDR='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
def extra():
    z=file(D/'origins.json');check(HERE/'extended_dates22.py',z['program'])
    data=read(check(D/'origins.npz',z['address']))
    m=file(EXPAND/'union.json')
    a=read(check(EXPAND/'union.npz',m['packet']),'address')['address']
    selected=a[data['selected']]
    rows=np.setdiff1d(data['donor'],selected)
    assert len(rows)==185143 and not np.intersect1d(rows,selected).size
    return rows
def retrieve(rows):
    names=[None]*len(rows)
    w=rows[rows>=BASE]-BASE
    x=rows[rows<BASE]
    assert len(x)==7339 and len(w)==177804
    position=np.load(check(ROOT/'phase4b/2026-12-06/manifests/compound_disjoint_keep_positions.npy',INDEX))
    raw=read(check(ROOT/'phase15_2026-12-19/molecular/mapping.npz',BADDR),'raw')['raw']
    order=position[raw[x]];assert np.all(np.diff(order)>0)
    db=check(ROOT/'phase2d/2026-12-04/reference/reference.sqlite',SQL)
    handle=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        for j in range(0,len(order),720):
            pick=order[j:j+720].tolist()
            query='SELECT position,smiles FROM reference WHERE position IN ('+','.join('?'for _ in pick)+') ORDER BY position'
            data=handle.execute(query,pick).fetchall()
            assert [r[0]for r in data]==pick
            for k,r in enumerate(data):names[j+k]=r[1].encode('utf8')
    finally:handle.close()
    scan=read(check(ROOT/'phase15_2026-12-19/molecular/w_input/observations.npz',MAPPING),'raw')['raw']
    pos=np.full(1194570,-1,'i4')
    pos[scan[w]]=len(x)+np.arange(len(w))
    with check(ROOT/'phase13_2026-12-18/competition/outputs/breadth/molecules.tsv',TABLE).open('rb')as stream:
        next(stream)
        for i,line in enumerate(stream):
            if pos[i]<0:continue
            row,_,text=line.rstrip(b'\n\r').split(b'\t')
            assert int(row)==i and text
            names[pos[i]]=text
    assert all(names)
    return names
def work(job):
    identities.FOLDER=D/'coalesced'
    return identities.panel(job)
def main():
    import rdkit
    rows=extra();names=retrieve(rows)
    code=dict(source=sha(Path(__file__)),chemistry=sha(HERE/'identify22.py'),origins=sha(D/'origins.json'),
              reference=SQL,position=INDEX,archive=TABLE,crosswalk=MAPPING,broad=BADDR)
    stamp=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    jobs=[(i,names[i:i+2500],stamp)for i in range(0,len(names),2500)]
    blocks={}
    with ProcessPoolExecutor(max_workers=4)as pool:
        for i,(offset,h)in enumerate(pool.map(work,jobs)):
            blocks[str(offset)]=h
            if i%10==0:log('coalesced chemistry',i+1,len(jobs))
    report(D/'coalesced.json',dict(inputs=code,keys=sig(rows),size=len(rows),blocks=blocks,snapshot=stamp,
               rdkit=rdkit.__version__))
if __name__=='__main__':main()
