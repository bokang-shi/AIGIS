"""Independent replay on every unsigned later within-molecule receptor pair.

Only queried addresses are present. A historical C/P requirement of four
discordances, including at least one in each direction, admits a sensitivity
arm. The primary arm retains the ten-discordance, two-per-direction rule.
Extra structures are encoded separately. Original descriptor files and
issued slates are immutable. No development response is exposed.
"""
from isomer_panels22 import *
from isomer_vocabulary22 import palette,describe,DESCRIPTORS,STEP,molecules,WIDE,QUERIES
from isomer_experts22 import inputs,task
from extended_window22 import questions
import argparse
BLIND=LOCATION/'comparison'
def make():
    v=questions()
    q=v.keys//P;t=(v.keys%P).astype('i8')
    ends=np.searchsorted(q,q,side='right')
    num=ends-np.arange(len(q))-1
    i=np.repeat(np.arange(len(q)),num)
    j=np.arange(len(i))+np.repeat(np.arange(len(q))+1+num-num.cumsum(),num)
    eq(q[i],q[j]);assert np.all(t[i]<t[j])
    pairs=t[i]*P+t[j]
    assert len(pairs)==22406
    base=ledger()
    pair=np.unique(pairs)
    counts=cell(base.cp,pair//P,pair%P)
    a,b,c,z=counts
    accept=((b+c)>=4)&(np.minimum(b,c)>=1)
    keys=pair[accept]
    which=np.isin(pairs,keys)
    requests=np.sort(pairs[which]*N+q[i[which]])
    assert np.all(np.diff(requests)>0)
    eq(np.unique(requests//N),keys)
    setup=NS(pair=keys,ptr=np.searchsorted(requests,keys*N).tolist()+[len(requests)],
        q=(requests%N).astype('i4'),hist=counts[:,accept].T.astype('i4'))
    setup.ptr=np.asarray(setup.ptr)
    d=corpus();y=panel(d,setup)
    prior,manifest=inputs()
    extra=np.setdiff1d(y['address'],prior.address)
    index=np.r_[prior.address,extra]
    assert len(np.unique(index))==len(index)
    back=np.argsort(index)
    remap=back[np.searchsorted(index[back],y['address'])]
    eq(index[remap],y['address'])
    y['training']=remap[y['training']].astype('i4')
    y['probe']=remap[y['probe']].astype('i4')
    eq(index[y['training']],y['molecule'])
    eq(index[y['probe']],setup.q+HISTORICAL)
    y.update(additional=extra,address=index)
    dst=BLIND/'panels.npz';npz(dst,**y)
    report(dst.with_suffix('.json'),dict(script=sha(Path(__file__)),source=manifest,questions=v.doc,training=d.receipt,
         all=len(pairs),qualified=len(requests),pairs=len(keys),extra=len(extra),ids=sig(index),columns=sha(dst),
         upstream=sha(HERE/'isomer_panels22.py'),table=base.digest))
    log('complete',len(keys),len(requests),len(extra));memory()
def signed_inputs():
    path=BLIND/'panels.json'
    m=file(path)
    check(HERE/'isomer_panels22.py',m['upstream'])
    check(LOCATION/'panel.json',m['source'])
    assert m['script']==sha(Path(__file__))
    d=read(check(path.with_suffix('.npz'),m['columns']))
    assert sig(d['address'])==m['ids']
    return NS(**d),sha(path)
def additional():
    import rdkit
    d,pin=signed_inputs()
    s=molecules()
    records=[s[i]for i in d.additional];del s
    maker=palette()
    directory=BLIND/'more'
    config=dict(program=sha(HERE/'isomer_vocabulary22.py'),source=pin,rdkit=rdkit.__version__,
           smiles=hashlib.sha256(b'\n'.join(records)).hexdigest(),historical=WIDE,query=QUERIES)
    counts={k:0 for k in DESCRIPTORS};files={}
    for j in range(0,len(records),STEP):
        pack=describe(records[j:j+STEP],maker)
        p=directory/f'p{j:06}.npz'
        npz(p,**pack);files[p.name]=sha(p)
        for k in counts:counts[k]+=len(pack[k+'_count'])
        memory('tile')
    report(directory/'ready.json',dict(parameters=config,files=files,rows=len(records),counts=counts))
def library(d,pin):
    p=BLIND/'more/ready.json';m=file(p)
    assert m['parameters']['source']==pin
    directory=LOCATION/'fingerprints'
    doc=file(directory/'complete.json')
    check(HERE/'isomer_vocabulary22.py',doc['config']['code'])
    assert doc['config']['code']==m['parameters']['program']
    assert doc['config']['rdkit']==m['parameters']['rdkit']
    assert len(d.address)==doc['atoms']+m['rows']
    tiles=[]
    for k in sorted(doc['files']):
        root=check(directory/k,doc['files'][k])
        meta=file(root);tiles.append(check(root.with_suffix('.npz'),meta['arrays']))
    tiles.extend(check(p.parent/k,m['files'][k])for k in sorted(m['files']))
    frames={}
    for label in ('paths','stereo','family','torsions'):
        size=doc['counts'][label]+m['counts'][label]
        lengths=np.empty(len(d.address),'i4')
        vals=np.empty(size,'u2')
        vocab=np.empty(size,'u8'if label=='torsions'else'u4')
        locus=offset=0
        for f in tiles:
            a,b,c=read(f,label+'_size',label+'_index',label+'_count').values()
            lengths[locus:locus+len(a)]=a;locus+=len(a)
            vocab[offset:offset+len(b)]=b;eq(vocab[offset:offset+len(b)],b)
            vals[offset:offset+len(c)]=c;offset+=len(c)
        assert offset==size and locus==len(d.address)
        index=np.unique(vocab)
        dst=np.empty(size,'i4')if vocab.dtype.itemsize==8 else vocab.view('i4')
        for i in range(0,size,262144):
            sl=slice(i,i+262144)
            dst[sl]=np.searchsorted(index,vocab[sl])
        ptr=np.r_[0,lengths.cumsum()].astype('i4')
        sparse=csr_matrix((vals,dst,ptr),shape=(len(d.address),len(index)),copy=False)
        assert sparse.has_canonical_format
        frames[label]=sparse
        del vals,dst,vocab,index,ptr
        gc.collect();memory('loaded '+label)
    atoms=np.vstack([read(f,'atoms')['atoms']for f in tiles])
    return frames,atoms,dict(add=sha(p),legacy=sha(directory/'complete.json'))
def generate():
    d,pin=signed_inputs()
    x,atoms,manifest=library(d,pin)
    values=defaultdict(list);checks=defaultdict(list)
    for i in range(len(d.pair)):
        payload,quality,_=task(d,x,atoms,i)
        for k,v in payload.items():values[k].append(v)
        for k,v in quality.items():checks[k].append(v)
        if i%125==0:memory('pair '+str(i))
    forecasts=np.column_stack([np.concatenate(v)for v in values.values()]).astype('f')
    diagnostic=np.column_stack(list(checks.values())).astype('f')
    assert np.isfinite(forecasts).all()and np.isfinite(diagnostic).all()
    p=BLIND/'issues.npz'
    npz(p,forecasts=forecasts,names=np.asarray(list(values)),diagnostics=diagnostic,fields=np.asarray(list(checks)))
    report(p.with_suffix('.json'),dict(model=sha(HERE/'isomer_experts22.py'),input=pin,
          features=manifest,calls=len(d.query),scores=sig(forecasts),packet=sha(p),script=sha(Path(__file__))))
    log('receipted',len(forecasts));memory()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['make','encode','run'])
    {'make':make,'encode':additional,'run':generate}[p.parse_args().job]()
