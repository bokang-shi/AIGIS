"""Exact receptor-specific chemistry at first report or supplied request.

The visible collection stops strictly before the receiver year. The same
operator scores a single ligand–target address or the entire offer sheet.
A co-request cannot change any query score. Measured addresses appear
in a separate call from the free candidate slates. None of the subsequent
signs or labels enters this feature generator.
"""
from prospect_blindpair22 import *
import subprocess,ctypes
REGISTRATION='23f4e3eb3c46443b9c0dc79bb5be5a588cefa0f182611768352a6192a260e902'
CANDIDATES='69200b4fc83499fc3dea0a5e3d34fc36b659a83e2f0e3b0e688d1d3be6dc0841'
def sources():
    return {name:sha(Path(__file__).with_name(name))for name in (
     'receptor_scan22.py','receptor_scan22.cpp','prospect_input22.py','prospect_blindpair22.py')}
def prepare(d,scratch,threads):
    source=Path(__file__).with_name('receptor_scan22.cpp')
    binary=scratch/'receptor.so'
    options=['g++','-O3','-std=c++17','-fopenmp','-march=native','-ffp-contract=off','-fPIC','-shared']
    subprocess.run([*options,str(source),'-o',str(binary)],check=True)
    module=ctypes.CDLL(str(binary))
    i=ctypes.c_int;v=ctypes.c_void_p
    module.density.argtypes=[i,v,v,i];module.density.restype=None
    module.scan.argtypes=[i]+[v]*9+[i];module.scan.restype=None
    fp=np.ascontiguousarray(d.fp)
    assert fp.dtype==np.uint8 and fp.shape==(d.n+len(d.q),5,256)
    size=np.empty(fp.shape[:2],'i4')
    module.density(len(fp),fp.ctypes.data,size.ctypes.data,threads)
    EQ(np.unpackbits(fp[::101],axis=2).sum(2),size[::101])
    assert size.min()>=0 and size.max()<=2048
    return NS(fp=fp,mass=size,scan=module.scan,workers=threads,
        proof=dict(engine=sha(binary),density=digest(size),options=options,threads=threads))
def historical(d,f):
    h=f.history
    assert (d.year[h]<f.year).all()and not np.intersect1d(d.i[h],f.index).size
    order=np.argsort(d.t[h],kind='stable')
    g=h[order]
    t=d.t[g];position=np.searchsorted(t,np.arange(S+1)).astype('i4')
    assert position[-1]==len(h)
    ligand=d.i[g].astype('i4')
    n=np.bincount(ligand)
    sign=d.y[g].astype('i1')
    active=np.bincount(ligand,weights=sign>0)
    assert np.isin(sign,[-1,1]).all()
    year=(f.year-d.year[g]).astype('f')
    paper=np.bincount(d.document[g])
    # The nearest donor's auxiliary values may use its other old targets.
    # Remove the current target when measuring overall donor selectivity.
    prevalence=(active[ligand]-(sign>0)+1.)/(n[ligand]+1.)
    aux=np.column_stack([np.exp(-(year-1.)/5.),1./np.sqrt(n[ligand]),d.px[g],d.observed[g],prevalence,
                 np.log1p(paper[d.document[g]]),d.endpoint[g],d.source[g]]).astype('f')
    assert aux.shape==(len(g),8)and np.isfinite(aux).all()
    return NS(perm=g,offset=position,donor=ligand,sign=sign,aux=aux,
           proof=dict(receiver=f.control,events=digest(g),labels=digest(sign),auxiliary=digest(aux)))
def requests(d,f,topic):
    if f.year<FUTURE:
        assert topic=='measure'
        q=np.searchsorted(f.index,d.i[f.observed]);t=d.t[f.observed]
        EQ(d.i[f.observed],f.index[q])
        bank={};receipt=f.control['labels']
    elif topic=='measure':
        q,t=contacts(d,NS(date=FUTURE),'measure')
        bank={};receipt=PACK
    else:
        codes=[];bank={}
        for mode in ('ind','joint'):
            row,idx=contacts(d,NS(date=FUTURE),mode)
            codes.append(row.astype('i8')*S+idx)
            bank[mode]=INCUMBENT
        if topic=='ranking':
            root,scratch=folder('rkPanelA')
            p=root/'material.json';assert sha(p)==REGISTRATION
            x=json.loads(p.read_bytes());assert x['input']==CANDIDATES
            EQ(digest(d.axis),x['axis']);EQ(digest(d.q.astype('i8')),x['roster'])
            for name,h in x['issued'].items():
                card=root/(name+'.json');assert sha(card)==h
                r=json.loads(card.read_bytes())
                raw=data(scratch/(name+'.npz'),r['values'],['ids','q','axis'])
                for k,v in raw.items():assert digest(v)==r['properties'][k]
                EQ(raw['q'],d.q);EQ(raw['axis'],d.axis)
                idx=np.searchsorted(d.axis,raw['ids']);EQ(d.axis[idx],raw['ids'])
                codes.append((np.arange(len(idx))[:,None]*S+idx).ravel())
                bank[name]=h
        vals=np.unique(np.concatenate(codes))
        q,t=np.divmod(vals,S)
        receipt=REGISTRATION if topic=='ranking'else INCUMBENT
    q=np.ascontiguousarray(q,dtype='i4');t=np.ascontiguousarray(t,dtype='i4')
    assert np.all(np.diff(q.astype('i8')*S+t)>0)and q.min()>=0 and q.max()<len(f.index)
    assert t.min()>=0 and t.max()<S
    return NS(row=q,t=t,idx=f.index[q].astype('i4'),meta=dict(source=receipt,inputs=bank,q=digest(q),t=digest(t)))
def bridge(engine,h,r):
    order=np.argsort(r.t,kind='stable')
    arrays=[engine.fp,engine.mass,r.idx[order],r.t[order],h.offset,h.donor,h.sign,h.aux]
    n=len(order)
    output=np.zeros((n,2,46),'f')
    assert all(a.flags['C_CONTIGUOUS'] for a in arrays)
    assert r.idx.min()>=0 and r.idx.max()<len(engine.fp)
    engine.scan(n,*[a.ctypes.data for a in arrays],output.ctypes.data,engine.workers)
    result=np.empty_like(output);result[order]=output
    assert np.isfinite(result).all()
    return result
def inspect(engine,h,r,result,seed):
    chosen=np.random.default_rng(seed).choice(len(r.t),min(21,len(r.t)),replace=False)
    small=NS(idx=r.idx[chosen],t=r.t[chosen])
    EQ(bridge(engine,h,small),result[chosen])
    # Independent pure NumPy verification of best and second-best matches.
    lookup=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('i4')
    for a in chosen:
        t=r.t[a];address=np.arange(h.offset[t],h.offset[t+1])
        for p,cls in enumerate((1,-1)):
            use=address[h.sign[address]==cls]
            if not len(use):
                assert not result[a,p,:25].any()
                continue
            ids=h.donor[use]
            q=r.idx[a]
            common=lookup[engine.fp[ids]&engine.fp[q]].sum(2)
            sim=common/np.maximum(1,engine.mass[ids]+engine.mass[q]-common)
            values=np.sort(np.vstack([sim,np.zeros((2,5))]),axis=0)[::-1]
            np.testing.assert_allclose(values[:2].ravel(),result[a,p,:10],atol=2.e-6)
            agg=.15*sim.sum(1)+.10*sim.min(1)+.15*sim.max(1)
            best=np.sort(np.r_[agg,np.zeros(8)])[::-1][[0,1,2,4,7]]
            np.testing.assert_allclose(best,result[a,p,20:25],atol=2.e-6)
    return digest(chosen)
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--topic',nargs='+',default=['measure','ranking'],choices=['measure','ranking','ordered'])
    parser.add_argument('--years',nargs='+',default=list(range(2024,2011,-1)),type=int)
    cfg=parser.parse_args()
    home,temp=folder(os.environ['UNIT'])
    for p in (home,temp):p.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS'])
    torch.set_num_threads(1)
    d=registered()
    engine=prepare(d,temp,threads)
    log('compiled',engine.proof)
    states={}
    for year in cfg.years:
        assert START<=year<=FUTURE
        f=frame(d,year);history=historical(d,f)
        for topic in cfg.topic:
            if year<FUTURE and topic!='measure':continue
            record_id=f'{year}_{topic}'
            disk=temp/(record_id+'.npz');card=home/(record_id+'.json')
            addresses=requests(d,f,topic)
            cost=history.offset[addresses.t+1]-history.offset[addresses.t]
            log('requests',year,topic,len(cost),int(cost.sum()))
            assumptions=dict(calendar=history.proof,query=addresses.meta,code=sources(),
                backend=engine.proof,eligible=d.pin)
            if card.exists():
                note=json.loads(card.read_bytes())
                assert note['proof']==assumptions and note['data']==sha(disk)
            else:
                before=time.time()
                result=bridge(engine,history,addresses)
                controls=inspect(engine,history,addresses,result,743+year)
                payload=dict(rows=addresses.row,target=addresses.t,feature=result.astype('f2'))
                assert np.isfinite(payload['feature']).all()
                atomic(disk,lambda f:np.savez(f,**payload))
                note=dict(proof=assumptions,data=sha(disk),size=disk.stat().st_size,contacts=len(cost),
                      checks=controls,comparisons=int(cost.sum()),seconds=time.time()-before,
                      fields={k:digest(v)for k,v in payload.items()})
                record(card,note)
                del payload,result
            states[record_id]=sha(card);log('sealed',record_id,states[record_id],round(note['seconds'],1))
    out=home/'sealed.json'
    record(out,dict(study=sources(),inputs=d.pin,parameters=vars(cfg),fields=states,
            job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('finished',sha(out),len(states))
if __name__=='__main__':run()
