"""Construct calendar-specific anonymous Joint libraries and peer evidence.

The first 12 annual libraries predict first-year reports for new identities
from chemical structures and strictly older analogues. Historical libraries
are partitioned using hashed chemistry so their sizes resemble the supplied
libraries, without using assay, paper, target or response for membership.
The genuine submitted cohort retains its original four owner partitions.
"""
from prospect_material22 import *
import ctypes,subprocess
SERIES='6ae866572d88c88f76351e846401ac110a0f2d05abf0aaf1130052adcf08e189'
DEGREE=24
ADD=16
COLUMNS=48
LIMIT=4550
def implementation():
    return dict(local=local_spec(),program=sha(Path(__file__)),engine=sha(Path(__file__).with_name('prospect_exchange22.cpp')),
              owners=SERIES,width=DEGREE,rescue=ADD,channels=COLUMNS,library=LIMIT)
def build(scratch):
    p=Path(__file__).with_name('prospect_exchange22.cpp')
    library=scratch/'flow_peer.so'
    subprocess.run(['g++','-std=c++17','-ffp-contract=off','-O3','-march=native','-shared','-fPIC',str(p),'-o',str(library)],check=True)
    obj=ctypes.CDLL(str(library));i,v=ctypes.c_int,ctypes.c_void_p
    obj.link_chem.argtypes=[i,v,v,v];obj.link_chem.restype=None
    obj.exchange.argtypes=[i,i]+[v]*9;obj.exchange.restype=None
    return obj
def ptr(*data):
    assert all(a.flags.c_contiguous for a in data)
    return [v.ctypes.data for v in data]
def historic(d,frame0):
    s=frame0.index;n=len(s)
    target=max(1,int(round(n/LIMIT)))
    rng=np.random.default_rng(915337+frame0.year)
    # Alternate series-coherent and dispersed libraries across years.
    # Design uses prior chemistry only. Owners with unavailable frameworks
    # are assigned their own independent pseudo-random key.
    cohort=np.arange(n)
    if frame0.year%3:
        group=d.group[s].astype('i8')
        known=d.available[s]
        group[~known]=-(cohort[~known]+1)
        _,inv=np.unique(group,return_inverse=True)
        order=np.argsort(rng.permutation(int(inv.max()+1))[inv.ravel()],kind='stable')
    else:
        order=rng.permutation(n)
    out=[]
    for q in np.array_split(order,target):
        a=np.sort(q).astype('i4')
        out.append((a,a,a))
    return out
def actual(d):
    root=Path(os.environ['XXII'])/'results/ranking/series/rkSeriesA'
    p=root/'manifest.json';assert sha(p)==SERIES
    doc=json.loads(p.read_bytes())
    result=[]
    for k in range(4):
        path=root/f'edges{k}.npz'
        z=data(path,doc['edges'][path.name],['q','owner','rep'])
        i=np.searchsorted(d.q,z['q']).astype('i4')
        np.testing.assert_array_equal(d.q[i],z['q'])
        reps=z['rep'];key=z['owner']
        mapper={key[x]:i[x]for x in reps}
        assert len(mapper)==len(reps)==len(np.unique(key))
        canonical=np.asarray([mapper[x]for x in key],dtype='i4')
        result.append((i,i[reps],canonical))
    return result
def checks(bits,neighbors,weight):
    n=len(bits)
    assert np.isfinite(weight).all()and weight.min()>=0. and weight.max()<=1.000001
    assert (neighbors!=np.arange(n)[:,None]).all()and neighbors.min()>=0 and neighbors.max()<n
    assert (np.diff(np.sort(neighbors,axis=1),axis=1)>0).all()
    assert (np.diff(weight[:,:,0],axis=1)<=0.).all()
    q=np.random.default_rng(1798).choice(n,min(48,n),replace=False)
    a=np.unpackbits(bits[q],axis=-1)[:,None]
    b=np.unpackbits(bits[neighbors[q]],axis=-1)
    s=(a&b).sum(-1)/np.maximum(1,(a|b).sum(-1))
    expected=.15*s.sum(-1)+.10*s.min(-1)+.15*s.max(-1)
    diff=float(np.abs(s-weight[q,:,1:]).max())
    assert np.abs(expected-weight[q,:,0]).max()<.000001 and diff<.000001
    return dict(pairs=len(q)*DEGREE,maximum=diff)
def graph(year,d,engine):
    t=time.time()
    f=frame(d,year)
    groups=actual(d)if year==FUTURE else historic(d,f)
    n=len(f.index)
    np.testing.assert_array_equal(np.sort(np.concatenate([v[0]for v in groups])),np.arange(n))
    neighbors=np.empty((n,DEGREE),'i4');weight=np.empty((n,DEGREE,6),'f')
    ref=np.empty(n,'i4');library=np.empty(n,'i2');audit=[]
    for name,(index,reps,own)in enumerate(groups):
        total=len(reps);assert total>DEGREE
        # Break ties by molecular content. If two representatives have
        # identical five-view bits, the lower owner position wins.
        raw=np.ascontiguousarray(d.fp[f.index[reps]])
        assert raw.dtype==np.uint8 and raw.shape==(total,5,256)
        order=np.asarray([hashlib.sha256(v).digest()for v in raw],dtype='S32').argsort(kind='stable')
        unique=reps[order]
        bits=raw[order]
        links=np.empty((total,DEGREE),'i4');affinity=np.empty((total,DEGREE,6),'f')
        engine.link_chem(total,*ptr(bits,links,affinity))
        proof=checks(bits,links,affinity)
        inverse=np.full(n,-1,'i4');inverse[unique]=np.arange(total)
        ix=inverse[own]
        assert (ix>=0).all()
        neighbors[index]=unique[links[ix]];weight[index]=affinity[ix]
        ref[index]=own;library[index]=name
        audit.append(dict(rows=len(index),owners=total,input=digest(unique),aliases=digest(own),sample=proof))
    np.testing.assert_array_equal(ref[ref],ref)
    assert (library[neighbors]==library[:,None]).all()
    assert (ref[neighbors]!=ref[:,None]).all()
    assert (ref[neighbors]==neighbors).all()
    log('linked',year,n,len(groups),round(time.time()-t,1))
    return NS(neighbor=neighbors,weight=weight,representative=ref,library=library,proof=audit)
def consolidate(d,yr,source,prior,output,work):
    # If already published by the Independent worker, reuse the annual
    # packet. Otherwise compute only missing panels from the saved search.
    registered,old=folder(prior)
    card=registered/f'{yr}.json'
    if card.is_file():
        m=json.loads(card.read_bytes())
        assert m['procedure']['script']==local_spec()
        check0=m['procedure']['selection']
        assert check0==frame(d,yr).control
        assert m['procedure']['inputs']==d.pin
        path=old/f'{yr}.npz'
        assert sha(path)==m['file']
        return card,path
    location=output/'local';scratch=work/'local'
    for x in (location,scratch):x.mkdir(parents=True,exist_ok=True)
    transform(d,source,location,scratch,yr,chunk=128)
    return location/f'{yr}.json',scratch/f'{yr}.npz'
def exchange(year,index,g,engine,output,work):
    t=time.time();card,path=index;meta=json.loads(card.read_bytes())
    assert sha(path)==meta['file']
    with np.load(path,allow_pickle=False)as z:
        ids=z['ids'];a=z['features'];context=z['context'];q=z['q']
    assert digest(ids)==meta['hashes']['ids']and digest(a)==meta['hashes']['features']
    assert a.shape==(len(ids),64,64)and ids.shape==(len(q),64)
    assert ids.dtype==np.int16 and ids.min()>=-1 and ids.max()<S
    scores=a.astype('f')
    assert scores.flags.c_contiguous
    assert len(g.neighbor)==len(q)
    candidate=np.full((len(q),OBSERVATIONS+ADD),-1,'i2')
    x=np.zeros((len(q),OBSERVATIONS+ADD,COLUMNS),'f2')
    for k in np.unique(g.library):
        slots=np.flatnonzero(g.library==k).astype('i4')
        representatives=np.unique(g.representative[slots])
        shown=ids[representatives,:16].ravel().astype('i4')
        load=np.expm1(scores[representatives,:16,0].ravel())/500.
        ok=shown>=0
        prevalence=np.bincount(shown[ok],weights=load[ok],minlength=S).astype('f')
        targets=np.empty((len(slots),candidate.shape[1]),'i2')
        features=np.zeros((len(slots),candidate.shape[1],COLUMNS),'f')
        refs=g.representative[slots];edges=g.neighbor[slots];values=g.weight[slots]
        engine.exchange(len(slots),len(representatives),*ptr(slots,refs,edges,values,ids,scores,prevalence,targets,features))
        np.testing.assert_array_equal(targets[:,:OBSERVATIONS],ids[slots])
        assert np.isfinite(features).all()and targets.max()<S and targets.min()>=-1
        sorted_=np.sort(targets,axis=1)
        assert ((np.diff(sorted_,axis=1)!=0)|(sorted_[:,1:]<0)).all()
        candidate[slots]=targets;x[slots]=features.astype('f2')
    assert np.isfinite(x).all()
    extra=(candidate[:,OBSERVATIONS:]>=0).sum(1)
    archive=dict(q=q,ids=candidate,context=context,features=a,peers=x,links=g.neighbor,
           signs=g.weight,owner=g.representative,library=g.library)
    # Features and links carry information from structures and prior years
    # only. All learning labels are incorporated by a separate program.
    f=work/f'{year}.npz';receipt=output/f'{year}.json'
    atomic(f,lambda file:np.savez(file,**archive))
    manifest=dict(engine=implementation(),origin=sha(card),source=meta['procedure'],
        calendar=meta['manifest'],columns=meta['fields'],archive=sha(f),bytes=f.stat().st_size,
        fields={k:digest(v)for k,v in archive.items()},libraries=g.proof,mean_new=float(extra.mean()))
    record(receipt,manifest)
    log('joined',year,len(q),len(g.proof),round(float(extra.mean()),3),round(time.time()-t,2),f.stat().st_size)
    return sha(receipt)
def run():
    p=argparse.ArgumentParser();p.add_argument('search');p.add_argument('prior')
    a=p.parse_args()
    output,work=folder(os.environ['UNIT'])
    for path in (output,work):path.mkdir(exist_ok=True,parents=True)
    engine=build(Path(os.environ['TMPDIR']))
    torch.set_num_threads(1);d=registered()
    years=list(range(FUTURE,START-1,-1))
    threads=int(os.environ['THREADS']);assert threads>=8
    # Futures share immutable historical chemistry. Each output has one writer.
    cards={}
    def work_one(yr):
        if (output/f'{yr}.json').exists():
            r=output/f'{yr}.json';m=json.loads(r.read_bytes())
            assert m['engine']==implementation()and m['archive']==sha(work/f'{yr}.npz')
            return sha(r)
        docs=consolidate(d,yr,a.search,a.prior,output,work)
        return exchange(yr,docs,linked[yr].result(),engine,output,work)
    with ThreadPoolExecutor(max_workers=threads-len(years))as indices:
        linked={yr:indices.submit(graph,yr,d,engine)for yr in years}
        with ThreadPoolExecutor(max_workers=len(years))as run:
            fut={run.submit(work_one,yr):yr for yr in years}
            for job in as_completed(fut):cards[str(fut[job])]=job.result()
    record(output/'complete.json',dict(engine=implementation(),cards=cards,control=d.pin,search=a.search,
        prior=a.prior,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
if __name__=='__main__':run()
