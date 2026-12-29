"""Apply the fixed 2023 two-neighbourhood calibration to smaller libraries.

Every molecule retains the physical owners of a single pre-drawn partition.
The second path receives 24 different-from-self owners strictly below .50
similarity within that same partition. The network, candidate weights and
regularization are identical to those fitted using the full 2023 context.
All test forecasts are issued before open development responses are read.
"""
from clock_union22 import *
from types import FunctionType
PIN='966288d0fbef8e9b230426ff84b7f78c40562bfc8c5d5630584a09a1f8b5d682'
CASES=('full','small_1','medium_1','small_2','medium_2','small_3','medium_3')

def scale_engine(temp):
    p=Path(__file__).with_name('clock_scales22.cpp')
    library=temp/'clock_scales.so'
    subprocess.run(['g++','-std=c++17','-ffp-contract=off','-O3','-march=native','-fopenmp',
            '-shared','-fPIC',str(p),'-o',str(library)],check=True)
    obj=ctypes.CDLL(str(library));i,v=ctypes.c_int,ctypes.c_void_p
    obj.contexts.argtypes=[i,i,i,v,v,v,v];obj.contexts.restype=i
    return obj

def approved(study):
    root=folder('rkConfirmBC')[0]
    def get(path,h):
        assert sha(root/path)==h,path
        return json.loads((root/path).read_bytes())
    r=get('receipt.json',PIN)
    assert r['calibration']==END and r['assessment']==FUTURE
    ledger=get('registered.json',r['registered'])
    assert ledger['target']==FROZEN and ledger['study']==sha(Path(__file__).with_name('clock_union22.py'))
    doc=get(study+'_registered.json',ledger['releases'][study])
    assert doc['measures']==0 and doc['configuration']==study
    models={}
    for kind,entries in doc['manifests'].items():
        arm={}
        for k,h in entries.items():
            tag=study+'_'+kind+'_'+k
            card=get(tag+'.json',h)
            pt=root/(tag+'.txt.gz')
            assert sha(pt)==card['sha256']and card['count']==30900 and card['rounds']==215
            net=gb.Booster(model_str=gzip.decompress(pt.read_bytes()).decode())
            assert net.current_iteration()==215 and net.feature_name()==card['columns']
            arm[k]=net
        models[kind]=arm
    return models,doc

def project(x,models,threads):
    n=x.n;i=x.row;j=x.col
    out={}
    for key in ('full','union'):
        features=x.fields[:,:len(x.inputs[key])]
        forecasts={}
        for target,net in models[key].items():
            assert net.feature_name()==x.names[:len(x.inputs[key])]
            forecasts[target]=net.predict(features,num_threads=threads).astype('f')
        conditioned=np.sqrt(forecasts['mass']*forecasts['active'])
        for cost,k in ((0.,'product'),(.12,'safeguard')):
            a=conditioned-cost*forecasts['weak']
            assert np.isfinite(a).all()
            z=np.full((n,S),-1.e10,'f')
            z[i[x.valid],j[x.valid]]=a[x.valid]
            out[key+'_'+k+'_opened']=stable(z)
            z[i[~x.near],j[~x.near]]=-1.e10
            out[key+'_'+k+'_limited']=stable(z)
    return out

def forecast(d,study,history,z,graph0,home,threads):
    models,doc=approved(study)
    original=calendar(d,FUTURE,study)
    assert original.proof['clock']==2022
    generate=FunctionType(profile.__code__,dict(profile.__globals__,calendar=lambda *_:original),
                      profile.__name__,profile.__defaults__,profile.__closure__)
    results={};issued={}
    for kind in CASES:
        first=history[f'{study}_{FUTURE}_{kind}']
        if kind=='full':
            alternate=history[f'{study}_{FUTURE}_far']
            assert alternate.manifest['policy']['links']==digest(graph0.peer[1])
        else:
            bundle=protocol(z,graph0,kind,threads)
            assert bundle.proof['parts']==first.manifest['policy']['parts']
            assert bundle.proof['below']==len(z.q)
            assert bundle.proof['smallest']==first.manifest['policy']['smallest']
            i=CONTEXTS.index(kind)
            assert np.max(graph0.weight[i])<.50 and np.all(graph0.peer[i]!=z.owner[:,None])
            m=dict(columns=bundle.names,policy=bundle.proof)
            targets=folder(os.environ['UNIT'])[1]/(study+'_'+kind+'_distant.npz')
            atomic(targets,lambda w:np.savez_compressed(w,x=bundle.x,**bundle.ids))
            alternate=NS(x=bundle.x,methods=bundle.ids,identity=sha(targets),manifest=m)
        # The v14 lookup occurs exclusively in the exact full-context check.
        compare=historical(d)if kind=='full'else None
        x=generate(d,study,FUTURE,[first,alternate],compare)
        if kind=='full':
            assert json.loads(json.dumps(x.metadata))==doc['receiver']
        methods=project(x,models,threads)
        if kind=='full':
            for k,v in methods.items():assert digest(v)==doc['issuance']['columns'][k]
        direct=first.methods['solo']
        methods.update(solo=direct,message=first.methods['message'],far=alternate.methods['message'])
        limited={k:digest(v)for k,v in methods.items()}
        for v in methods.values():
            assert v.shape==(len(z.q),10)and np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
            assert v.min()>=0 and v.max()<S
        no_contacts=first.x[:,first.manifest['columns'].index('similarity')]<.5
        assert no_contacts.sum()==first.manifest['policy']['below']
        # If the entire local slate already respects the distance cutoff,
        # all message-generating features and ordered forecasts must match.
        EQ(first.x[no_contacts],alternate.x[no_contacts])
        for method in ACTIONS:EQ(first.methods[method][no_contacts],alternate.methods[method][no_contacts])
        dest=home/(study+'_'+kind+'_orders.npz')
        atomic(dest,lambda w:np.savez_compressed(w,isolated=no_contacts,**methods))
        issued[kind]=dict(near=first.manifest['policy'],far=alternate.manifest['policy'],
            source=x.metadata,records=limited,ordered=sha(dest),identical=int(no_contacts.sum()),
            affected=int((~no_contacts).sum()))
        results[kind]=NS(data=methods,isolated=no_contacts)
        log('issued',study,kind,len(d.q),int(no_contacts.sum()),sha(dest))
        del x
        gc.collect()
    return issued,results

def metrics(bank,items,threads):
    scores={key:{k:score(bank,v)for k,v in item.data.items()}for key,item in items.items()}
    natural=scores['full']['solo']
    for k in scores:
        for key,val in natural.items():EQ(val,scores[k]['solo'][key])
    records={k:{j:values(bank,u)for j,u in v.items()}for k,v in scores.items()}
    # Average within a molecule before resampling its chemical group.
    # A different repeated partition never counts as extra test subjects.
    means={};panels={};sides={};study={};separate={}
    for family in ('full','small','medium'):
        tags=['full']if family=='full'else [family+'_'+str(i)for i in (1,2,3)]
        keys=scores['full'].keys()
        for method in keys:
            parts=[scores[k][method]for k in tags]
            name=family+'_'+method
            means[name]={key:np.mean([r[key]for r in parts],axis=0)for key in parts[0]}
            panels[name]={key:np.mean([records[k][method][key]for k in tags])for key in records['full'][method]}
        pairs=[('solo','message'),('message','far')]
        for k in ('product','safeguard'):
            a='full_'+k;b='union_'+k
            pairs.extend([('message',b+'_opened'),('solo',b+'_opened'),(a+'_limited',b+'_limited'),
                 (b+'_limited',b+'_opened'),(a+'_opened',b+'_opened')])
        for first,last in pairs:
            a=family+'_'+first;b=family+'_'+last
            sides[a+'__'+b]=difference(bank,means[a],means[b],False)
        # Descriptive only, denominators differ by partition.
        for label in tags:
            subset=items[label].isolated
            for g,ok in [('already_distant',subset),('nearby_present',~subset)]:
                included=bank.eligible&ok
                m=scores[label]
                separate[label+'_'+g]=dict(positive=int(included.sum()),rows=int(ok.sum()),
                    ap={key:float(v['map10'][included].mean())if included.any()else None for key,v in m.items()})
    boot=draws(bank,bank.clusters['chemistry'],list(sides),means,min(threads,10),4096)
    return dict(tables=records,panel=panels,contrasts=sides,bootstrap=boot,strata=separate)
def main():
    threads=int(os.environ['THREADS']);torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for p in (home,temp):p.mkdir(exist_ok=True,parents=True)
    d=registered();entries,_=authenticate(d,NS(input='rkContext',pin=FROZEN))
    # Retain the original implementation and only change the distance
    # predicate on the additional six context matrices.
    engine=scale_engine(temp)
    with threadpool_limits(limits=1,user_api='blas'):
        probes={};reports={};graph0=None;key=None
        for label in ('Guard','Dated'):
            z=inputs(d,FUTURE,label)
            token=[digest(v)for v in [z.q,z.owner,z.library,z.peer,z.weight]]
            if graph0 is None:
                graph0=links(d,z,engine,threads);key=token
                assert np.max(graph0.weight[1:])<.50
                log('strict distance',float(np.max(graph0.weight[1:])),graph0.proof['source'])
            assert token==key
            reports[label],probes[label]=forecast(d,label,entries,z,graph0,home,threads)
            del z
            gc.collect()
        record0=home/'registered.json.gz'
        stamp=seal(record0,dict(signals=reports,calibration=PIN,receiver=FROZEN,graph=graph0.proof,
               code=sha(Path(__file__)),contacts=sha(Path(__file__).with_suffix('.cpp')),clock=END,reader=FUTURE,
               job=os.environ['PBS_JOBID'],release=os.environ['REL'],outcomes=False))
        log('sealed',stamp)
        bank=evaluate_bank(d,FUTURE)
        grade={k:metrics(bank,p,threads)for k,p in probes.items()}
    final=seal(home/'summary.json.gz',dict(registration=stamp,grade=grade))
    log('complete',final)
if __name__=='__main__':main()
