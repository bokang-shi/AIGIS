"""Encode the original broad representatives with the same directed graph reader.

An encoding error never creates a synthetic labelled example. Any such row is
excluded by the model loader. The numerical placeholder only preserves indices.
"""
from extended_identity22 import *
from ligand_graph22 import units,META,COLUMNS,LINKS
GRAPHS=EXPAND/'graph'
def pack(job):
    import rdkit
    from rdkit import rdBase
    offset,samples,stamp=job
    out=GRAPHS/'blocks'/f'p{offset:06}.npz'
    payload=hashlib.sha256(b'\n'.join(samples)).hexdigest()
    if out.exists():
        v=read(out,'material','version','stamp','summary','rejected')
        assert v['material'].item()==payload and v['version'].item()==rdkit.__version__ and v['stamp'].item()==stamp
        return out.name,sha(out),v['summary'].sum(0),v['rejected'].tolist()
    rows=[];rejected=[]
    with rdBase.BlockLogs():
        for i,item in enumerate(samples):
            try:
                d=units(item)
                if len(d[2])and int((d[2].astype('i4')@np.array([16,8,4,1])).max())>=256:
                    raise ValueError('out-of-vocabulary bond')
                rows.append(d)
            except (ValueError,OverflowError,RuntimeError,AssertionError,IndexError)as error:
                if len(rejected)>=8:raise RuntimeError('too many unencodable ligands')from error
                rejected.append(i+offset)
                rows.append(units(b'C'))
    atoms,edges,bonds,erg,summary=zip(*rows);summary=np.asarray(summary,'f')
    npz(out,nodes=np.concatenate(atoms),edges=np.concatenate(edges),links=np.concatenate(bonds),
        erg=np.stack(erg),summary=summary,material=payload,stamp=stamp,version=rdkit.__version__,
        rejected=np.asarray(rejected,'i4'))
    return out.name,sha(out),summary.sum(0),rejected
def assemble(workers,part):
    import rdkit
    x=OUT/'ligand_graph/axis.json'
    c=file(x)
    assert c['rdkit']==rdkit.__version__ and c['source']==sha(HERE/'ligand_graph22.py')
    assert c['columns']==COLUMNS and c['edge']==LINKS and c['summary']==META
    pin=dict(encoder=c['source'],inputs=sha(HERE/'extended_identity22.py'),code=sha(Path(__file__)),roles=PINS)
    stamp=hashlib.sha256(json.dumps(pin,sort_keys=True).encode()).hexdigest()
    inputs=molecules()
    jobs=[(i,inputs[i:i+part],stamp)for i in range(0,TOTAL,part)]
    start=time.time();log('begin',len(jobs),stamp)
    counts=np.zeros(len(META));blocks={};fail=[]
    with ProcessPoolExecutor(max_workers=workers)as pool:
        for j,(name,h,v,errors)in enumerate(pool.map(pack,jobs)):
            blocks[name]=h;counts+=v;fail.extend(errors)
            if j%6==0:log('graphs',j+1,len(jobs),len(fail),round(time.time()-start,2))
    report(GRAPHS/'axis.json',dict(source=pin,rdkit=rdkit.__version__,stamp=stamp,matched=sha(x),
            columns=COLUMNS,edge=LINKS,summary=META,count=TOTAL,part=part,blocks=blocks,rejected=fail,
            fields=dict(zip(META,counts.tolist()))))
    log('done',len(fail),sha(GRAPHS/'axis.json'),round(time.time()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--part',type=int,default=3000)
    a=p.parse_args();assemble(a.workers,a.part)
