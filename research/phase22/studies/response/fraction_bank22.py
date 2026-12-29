"""Join two independently verified D histories at molecule and receptor IDs.

Use the historical 639,648 nM records plus accepted percentage assays and the
existing two-dose series. Access neither receiving measurements nor external
predictions. Preserve percentages, their concentrations and censoring flags
separately from the quantitative assays.
"""
import os,sys,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import dose22 as base
from dose22 import r
from paired_dose22 import data as percent,CARD
from types import SimpleNamespace as NS
ROOT=Path(os.environ['XXII'])
OUT=ROOT/'results/response'
SCR=Path(os.environ['SCR'])/'response'
PORTABLE='58dc251ad7c73e1f5c4892bf24ca17a7740dd0504cbf5ceb244e3f595549c13c'
UNIT='f03ac6d9fc42587dfefabd39c2fe3d84e94cf46e1e3ac41f9fe8739699647abc'
TAG='357991b30839d6709908c6ed2e5560d366536d1431c5106907b623df443a7e61'
def checked(p,h):
    assert r.sha(p)==h
    return json.loads(p.read_bytes())
def ledger(rows):
    """Reassemble the compact, authorised fingerprint blocks in historical order."""
    root=Path(os.environ['XX'])/'inputs/response/portable'
    rec=checked(root/'portable.json',PORTABLE)
    assert rec['training']==r.KEY and rec['role']=='historical only'
    assert rec['rows']==len(rows)==323810
    assert hashlib.sha256(np.asarray(rows,'<i8').tobytes()).hexdigest()==rec['indices']
    with np.load(r.H/'where_D.npz',allow_pickle=False)as z:loc=z['loc'][rows]
    x=np.empty((len(rows),5,256),'u1')
    seen=np.zeros(len(rows),'u1')
    def work(entry):
        src,idx,_=entry
        name=src.relative_to(r.R).as_posix()
        m=rec['blocks'][name]
        p=root/m['packet']
        assert m['packet']==name.replace('/','_')
        assert m['bytes']==p.stat().st_size and r.sha(p)==m['file']
        with np.load(p,allow_pickle=False)as z:
            np.testing.assert_array_equal(z['pos'],idx)
            assert z['x'].dtype==np.uint8 and z['x'].shape==(len(idx),5,256)
            x[idx]=z['x']
        return idx
    count=0
    with ThreadPoolExecutor(max_workers=8)as pool:
        for ids in pool.map(work,r.blocks(loc)):
            count+=1;seen[ids]+=1
    assert count==len(rec['blocks'])==163 and (seen==1).all()
    return x
def systematic(y,groups,rng):
    # Reassign outcomes only within a group, preserving its exact multiset.
    _,idx=np.unique(groups,axis=0,return_inverse=True)
    idx=idx.ravel()
    a=np.argsort(idx,kind='stable')
    b=np.lexsort((rng.random(len(idx)),idx))
    assert np.array_equal(idx[a],idx[b])
    result=y.copy()
    result[a]=y[b]
    return result
def paired(m,t,e,d,q,axis,seed):
    # Same paper, endpoint and molecule (or target), sign-consistent pairs.
    # Keep one entry per opposing candidate. Correctly censor tied reports.
    i=np.flatnonzero(q)
    u,v=(m,t) if axis=='mol' else (t,m)
    key,first,idx=np.unique(np.column_stack([d[i],e[i],u[i],v[i]]),axis=0,return_index=True,return_inverse=True)
    idx=idx.ravel()
    use=np.abs(np.bincount(idx,weights=q[i]))==np.bincount(idx)
    j=i[first[use]]
    _,g=np.unique(key[use,:3],axis=0,return_inverse=True)
    g=g.ravel()
    order=np.argsort(g*2+(q[j]>0),kind='stable')
    nneg=np.bincount(g[q[j]<0],minlength=g.max()+1)
    npos=np.bincount(g[q[j]>0],minlength=len(nneg))
    start=np.cumsum(nneg+npos)-nneg-npos
    amount=nneg*npos
    r=np.minimum(amount,112)
    ix=np.repeat(np.arange(len(amount)),r)
    rank=np.arange(len(ix))-(np.cumsum(r)-r)[ix]
    dense=amount[ix]>112
    rank[dense]=np.random.default_rng(seed).integers(amount[ix[dense]])
    good=j[order[start[ix]+nneg[ix]+rank//nneg[ix]]]
    bad=j[order[start[ix]+rank%nneg[ix]]]
    assert (v[good]!=v[bad]).all() and (q[good]>0).all() and (q[bad]<0).all()
    for y in (u,d,e):np.testing.assert_array_equal(y[good],y[bad])
    return np.column_stack([good,bad,ix]).astype('i4')
def main(tag):
    folder=OUT/tag
    dest=SCR/tag
    assert not (folder/'verified.json').exists()
    rsha=ROOT/'receipts'/('doseUnitA-'+TAG[:16]+'.json')
    for f,z in checked(rsha,TAG).items():assert r.sha(ROOT/f)==z['sha256']
    first=r.get_rows(False)
    second=percent()
    stamp=ROOT/'inputs/response/fraction'
    index=checked(stamp/'index.json',UNIT)
    p=stamp/'concentrations.npz'
    assert r.sha(p)==index['packet']and not index['screen_outcomes'] and index['percent']==CARD
    with np.load(p,allow_pickle=False)as z:valid=z['accepted'];dose=z['log_nM']
    assert valid.sum()==110432
    for k in ('biology','sequence','no_cavity','decoy'):
        np.testing.assert_array_equal(first.bio[k],second[k])
    focus=second['m'][valid]
    raw=second['ids'][focus]
    allrows=np.union1d(first.rows,raw)
    j=np.searchsorted(allrows,first.rows)
    h=np.searchsorted(allrows,raw)
    x=np.empty((len(allrows),5,256),'u1')
    x[j]=ledger(first.rows)
    again=np.isin(h,j)
    np.testing.assert_array_equal(x[h[again]],second['x'][focus[again]])
    x[h]=second['x'][focus]
    assert x[:,0].any(1).all()
    a=np.flatnonzero(np.isin(allrows,first.rows))
    assert np.array_equal(j,a) and len(second['query'])==573
    q=x.shape[0]
    query=second['query']
    assert hashlib.sha256(query.tobytes()).hexdigest()=='a642c8744957786827fabaca65bb2b367814b20542c68d4b0c3592cd2c9e16ac'
    role=second['dose'][valid]
    kind=(role>=0).astype('i4')
    y=(second['percent'][valid]*.01).clip(.003,.997).astype('f')
    levels=dose[valid]
    assert (levels[kind==1]==3+role[kind==1]).all()
    doc=second['doc'][valid]
    t=second['t'][valid]
    channel=second['k'][valid]
    assert np.isin(channel,(0,1)).all()and (t>=0).all()and (t<r.T).all()
    rng=np.random.default_rng(55619)
    permuted=systematic(y,np.column_stack([doc,h,levels,channel]),rng)
    compound=systematic(y,np.column_stack([doc,t,levels,channel]),rng)
    assert np.all(y[permuted!=y]>=0.) and np.sum(permuted!=y)>30000
    data=dict(x=np.concatenate([x,query]),rows=allrows,biology=first.bio['biology'],
        sequence=first.bio['sequence'],decoy=first.bio['decoy'],nocavity=first.bio['no_cavity'],
        m=j[first.m],target=first.t,doc=first.doc,endpoint=first.e,activity=first.y,value=first.p,
        category=first.k,limit=first.c,pm=h,pt=t,pdoc=doc,pkind=kind,pk=channel,amount=levels,
        inhibition=y,shuffle=permuted,swap=compound)
    with np.load(r.DATA,allow_pickle=False)as z:data['distant']=z['novel'][allrows]
    np.testing.assert_array_equal(data['distant'][h],second['novel'][valid])
    full=NS(**vars(first))
    _,opp=r.cross(full)
    opp[:,0]=j[opp[:,0]]
    opp[:,1]=j[opp[:,1]]
    data['opposed']=opp.astype('i4')
    for key in ['mol','prot']:
        data['compare_'+key]=paired(data['m'],first.t,first.e,first.doc,first.y,key,517)
    assert data['biology'].shape==(r.T,192) and len(data['x'])==q+573
    files={}
    dest.mkdir(exist_ok=True,parents=True)
    for name,x in data.items():
        assert not x.dtype.hasobject and np.isfinite(x).all()
        p=dest/(name+'.npy')
        tmp=p.with_suffix('.wait')
        with tmp.open('wb')as f:np.save(f,x,allow_pickle=False)
        tmp.replace(p)
        files[name]=r.sha(p)
    rec=dict(train_molecules=q,test_molecules=len(query),concentration=len(first.m),additional=int((kind==0).sum()),
       titration=int((kind==1).sum()),overlap=int(again.sum()),quant_mol=len(first.rows),
       amounts=UNIT,percent=CARD,portable=PORTABLE,raw=r.KEY,source=r.sha(Path(__file__)),arrays=files,held_labels=False,
       targets=r.T,side_molecules=int(np.unique(h).size),novel_molecules=int(data['distant'].sum()),
       shuffled=int((y!=permuted).sum()),swapped=int((y!=compound).sum()),
       pair_drug=len(data['compare_mol']),pair_protein=len(data['compare_prot']),opposite=len(opp))
    folder.mkdir(parents=True,exist_ok=True)
    r.note(folder/'verified.json',rec)
    r.say('VERIFIED',r.sha(folder/'verified.json'),{k:v for k,v in rec.items()if not k in ('arrays','amounts','percent','portable','raw')})
if __name__=='__main__':main(*sys.argv[1:])
