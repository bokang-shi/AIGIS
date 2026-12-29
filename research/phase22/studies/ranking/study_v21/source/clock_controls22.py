"""Controlled substitutions of the second chemistry graph at inference.

Every ordered target list comes from the first chemistry graph's union.
Reuse the same fitted second-channel trees throughout. In every method
keep the original library, owners, prevalence, contact budget and primary
input fixed. Vary the radius, physical contact identity or receptor votes.
"""
from clock_scales22 import *

CASES=('far','repeated','next','next_reweighted','null_1','null_2','null_3','below40','below60')
def scale_engine(temp):
    p=Path(__file__).with_name('clock_controls22.cpp')
    library=temp/'clock_controls.so'
    subprocess.run(['g++','-std=c++17','-ffp-contract=off','-O3','-march=native','-fopenmp',
            '-shared','-fPIC',str(p),'-o',str(library)],check=True)
    obj=ctypes.CDLL(str(library));i,v=ctypes.c_int,ctypes.c_void_p
    obj.contexts.argtypes=[i,i,i,v,v,v,v];obj.contexts.restype=i
    return obj


def links(d,z,engine,threads):
    n=len(z.q);size=len(CONTEXTS)
    ix=np.empty((size,n,K0),'i4')
    weight=np.empty((size,n,K0),'f')
    part=np.full((size,n),-1,'i4')
    owners=np.flatnonzero(z.owner==np.arange(n))
    archived=[]
    for tag in np.unique(z.library):
        block=np.flatnonzero(z.library==tag)
        rep=owners[z.library[owners]==tag]
        m=len(rep)
        bits=d.fp[z.q[rep]]
        assert bits.shape==(m,5,256)and bits.dtype==np.uint8
        perm=np.asarray([hashlib.sha256(v).digest()for v in bits],dtype='S32').argsort(kind='stable')
        rep=rep[perm];bits=np.ascontiguousarray(bits[perm])
        reverse=np.full(n,-1,'i4');reverse[rep]=np.arange(m,dtype='i4')
        mapping=reverse[z.owner[block]]
        assert (mapping>=0).all()
        group=np.zeros((size,m),'i4')
        peer=np.empty((size,m,K0),'i4');values=np.empty((size,m,K0),'f')
        status=engine.contexts(m,size,threads,*graphing.ptr(bits,group,peer,values))
        assert status==0
        ix[:,block]=rep[peer[:,mapping]];weight[:,block]=values[:,mapping]
        part[:,block]=group[:,mapping]+1000*int(tag)
        archived.append(dict(block=int(tag),q=len(block),owners=m,order=digest(rep),
            contacts=digest(peer),profiles=digest(values),partition=digest(group)))
    EQ(ix[0],z.peer);EQ(weight[0],z.weight)
    assert np.max(weight[1])<.50
    assert (part>=0).all()
    assert (z.owner[ix]==ix).all()and (z.owner[:,None]!=ix).all()
    assert (np.diff(np.sort(ix,axis=2),axis=2)>0).all()
    for i in range(size):EQ(part[i,ix[i]],np.broadcast_to(part[i,:,None],ix[i].shape))
    proof=dict(owners=digest(z.owner),source=digest(z.q),full=digest(ix[0]),
        excluded=int((weight[0,:,0]>=.5).sum()),implementation=sha(Path(__file__).with_suffix('.cpp')),
        actual=archived)
    return NS(peer=ix,weight=weight,part=part,owners=owners,proof=proof)

def build(d,study,history,z,link,root,temp,threads):
    models,doc=approved(study)
    original=calendar(d,FUTURE,study)
    assert original.proof['clock']==2022
    generate=FunctionType(profile.__code__,dict(profile.__globals__,calendar=lambda *_:original),
                      profile.__name__,profile.__defaults__,profile.__closure__)
    first=history[f'{study}_{FUTURE}_full']
    base=history[f'{study}_{FUTURE}_far']
    assert base.manifest['policy']['links']==digest(link.peer[1])
    assert base.manifest['policy']['values']==digest(link.weight[1])
    near=None;rows=None;fields=None
    proof={};orders=dict(solo=first.methods['solo'],message=first.methods['message'])
    slot={'far':1,'repeated':0,'next':2,'next_reweighted':2,'null_1':3,'null_2':4,'null_3':5,'below40':6,'below60':7}
    for name in CASES:
        k=slot[name];r=1 if name=='next_reweighted'else k
        if name=='far':alternate=base
        elif name=='repeated':alternate=first
        else:
            # Route all changes through the same original far protocol,
            # including its untouched negative-control roster.
            revised=NS(peer={1:link.peer[k]},weight={1:link.weight[r]},part={1:link.part[1]},owners=link.owners)
            bundle=protocol(z,revised,'far',threads)
            assert bundle.proof['control']==base.manifest['policy']['control']
            assert bundle.proof['parts']==first.manifest['policy']['parts']
            m=dict(columns=bundle.names,policy=bundle.proof)
            target=temp/(study+'_'+name+'_slot.npz')
            atomic(target,lambda w:np.savez_compressed(w,x=bundle.x,**bundle.ids))
            alternate=NS(x=bundle.x,methods=bundle.ids,identity=sha(target),manifest=m)
        # Full prior addresses never enter this replay.
        x=generate(d,study,FUTURE,[first,alternate])
        idx=x.near
        if near is None:
            near=x.col[idx];rows=x.row[idx];fields=x.fields[idx,:len(x.inputs['full'])]
        else:
            EQ(rows,x.row[idx]);EQ(near,x.col[idx]);EQ(fields,x.fields[idx,:len(x.inputs['full'])])
        # Project the identical ordered set of candidate rows.
        subset=NS(n=x.n,row=rows,col=near,near=np.ones(len(near),bool),
                   valid=np.ones(len(near),bool),fields=x.fields[idx],names=x.names,inputs=x.inputs)
        picks=project(subset,models,threads)
        for method in ('product','safeguard'):
            first_name='full_'+method+'_limited'
            key='union_'+method+'_limited'
            assert digest(picks[first_name])==doc['issuance']['columns'][first_name]
            if name=='far':
                assert digest(picks[key])==doc['issuance']['columns'][key]
                orders['baseline_'+method]=picks[first_name]
            orders[name+'_'+method]=picks[key]
        # Physical groups within a submitted library are never interchanged.
        repeated=(link.peer[1][:,:,None]==link.peer[k][:,None,:]).any(2)
        proof[name]=dict(links=digest(link.peer[k]),similarity=digest(link.weight[r]),
            target=digest(near),row=digest(rows),primary=digest(fields),full=digest(subset.fields),
            overlap=float(repeated.mean()),max_actual=float(link.weight[k].max())if k not in (3,4,5)else None,
            size=len(near),population=len(np.unique(rows)))
        log('issued',study,name,digest(orders[name+'_product']))
        del x,subset,picks
        gc.collect()
    p=root/(study+'_controls.npz')
    atomic(p,lambda w:np.savez_compressed(w,**orders))
    return dict(archive=sha(p),policy=proof,inputs=doc['manifests'],
             decisions={k:digest(v)for k,v in orders.items()}),orders

def compare(bank,orders):
    points={k:score(bank,v)for k,v in orders.items()}
    results={k:values(bank,v)for k,v in points.items()}
    for method in ('product','safeguard'):
        sample=[points['null_'+str(i)+'_'+method]for i in range(1,4)]
        out='scrambled_'+method
        points[out]={k:np.mean([v[k]for v in sample],axis=0)for k in sample[0]}
        results[out]={k:np.mean([results['null_'+str(i)+'_'+method][k]for i in range(1,4)])for k in results['message']}
    sides={}
    for arm in ('baseline','repeated','next','next_reweighted','scrambled','below40','below60'):
        for method in ('product','safeguard'):
            a=arm+'_'+method;b='far_'+method
            sides[a+'__'+b]=difference(bank,points[a],points[b],False)
    intervals=draws(bank,bank.clusters['chemistry'],list(sides),points,8,4096)
    return dict(outcomes=results,bootstrap=intervals,contrasts=sides)

def main():
    threads=int(os.environ['THREADS']);torch.set_num_threads(1)
    root,temp=folder(os.environ['UNIT'])
    for p in (root,temp):p.mkdir(exist_ok=True,parents=True)
    d=registered();entries,_=authenticate(d,NS(input='rkContext',pin=FROZEN))
    engine=scale_engine(temp)
    with threadpool_limits(limits=1,user_api='blas'):
        sealed={};held={};signal=None
        for name in ('Guard','Dated'):
            z=inputs(d,FUTURE,name)
            code=[digest(v)for v in (z.q,z.owner,z.library,z.peer,z.weight)]
            if signal is None:
                signal=code
                link=links(d,z,engine,threads)
                assert np.max(link.weight[6])<.4 and np.max(link.weight[7])<.6
                assert not (link.peer[0][:,:,None]==link.peer[2][:,None,:]).any()
                for j in (3,4,5):EQ(link.weight[j],link.weight[1])
            assert signal==code
            sealed[name],held[name]=build(d,name,entries,z,link,root,temp,threads)
            del z
            gc.collect()
        pin=seal(root/'controls.json.gz',dict(program=sha(Path(__file__)),graph=link.proof,
            profile=sha(Path(__file__).with_name('clock_scales22.py')),earlier=PIN,
            deployment=sealed,observed=False,distinct=len(link.owners)))
        log('sealed',pin)
        bank=evaluate_bank(d,FUTURE)
        results={name:compare(bank,v)for name,v in held.items()}
        log('complete',seal(root/'summary.json.gz',dict(controls=pin,grade=results)))
if __name__=='__main__':main()
