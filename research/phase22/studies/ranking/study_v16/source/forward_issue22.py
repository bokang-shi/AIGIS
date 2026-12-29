"""Issue both years with the identical fitted decision and donor cutoff.

The submitted query graph is rebuilt from unlabelled chemistry. No
measurement-address or archived ten-target order enters the projection.
"""
from forward_fit22 import *
import prospect_network22 as graphing
from scipy.special import expit,log_expit
COLUMNS=('reported','active','weak','proximity','broad','contacts','prior')
def load_all(scope):
    name='rk'+MARK[scope['setting']]+'Fit'
    root,_=folder(name);path=root/'sealed.json'
    card=json.loads(path.read_bytes())
    note=root/'design.json';assert sha(note)==card['study']
    cfg=json.loads(note.read_bytes())
    assert cfg['procedure']==basis_info()and cfg['year_stop']==2022 and cfg['query_labels']==0
    assert cfg['scope']==scope and cfg['correction']==OFFSET
    assert sorted(map(int,cfg['years']))==list(range(START,END))
    assert cfg['author']==sha(Path(__file__).with_name('forward_fit22.py'))
    assert cfg['learner']==sha(Path(__file__).with_name('receptor_selection22.py'))
    models={}
    for label in COLUMNS:
        if label in card['incidence']:
            p=root/'proximity/active.json'if label=='proximity'else root/(label+'.json')
            assert sha(p)==card['incidence'][label]
            item=json.loads(p.read_bytes())
            assert item['experiment']==card['study']
        else:
            p=root/label/'broad.json';assert sha(p)==card['conditional'][label]
            item=json.loads(p.read_bytes())
        binary=p.with_suffix('.txt.gz')
        assert sha(binary)==item['model']
        models[label]=gb.Booster(model_str=gzip.decompress(binary.read_bytes()).decode())
        assert models[label].current_iteration()==item['iterations']
    return models,dict(parent=name,marker=sha(path),receipt=card,study=cfg)
def landscapes(models,raw,prior,rank,context,threads):
    def predict(key,x):
        m=models[key]
        assert x.shape[1]==m.num_feature()
        score=m.predict(x,raw_score=True,num_threads=threads)
        return (score-np.log(OFFSET)if key in COLUMNS[:4]else score).astype('f')
    u=design(raw,prior,rank,context).astype('f')
    a=u[:,:92].reshape(-1,2,46)
    narrow=basis(a,prior,'contacts')
    full=basis(a,prior,'full')
    contact=np.column_stack([a[:,0,:25],a[:,1,:25]])
    x={'reported':u,'active':u,'weak':u,'proximity':contact,'broad':full,'contacts':narrow,'prior':prior}
    return np.column_stack([predict(k,x[k])for k in COLUMNS])
def emit(year,d,b,allow,engine,models,fit,proposal,threads,batch,home,temp):
    f,h,prior=year_basis(d,b,allow,year,True)
    assert len(f.observed)==0 and f.control['last']==CUTOFF-1
    n=len(f.index)
    assert not np.intersect1d(f.index,f.donors).size
    manifest=dict(fit=fit,input=proposal,scope=f.control,year=year,blind=True,history=h.proof,basis=prior.info,
          kernel=engine.proof,labels=0,addresses=0,program=sha(Path(__file__)),fields=list(COLUMNS),
          application=os.environ['REL'],job=os.environ['PBS_JOBID'])
    header=home/'projection.json';record(header,manifest)
    scores=np.empty((n,S,len(COLUMNS)),'f')
    nominees=np.empty((n,32),'i2')
    concentration=np.zeros((n,4),'f')
    start=time.monotonic();ix=np.arange(S,dtype='i4');restored={}
    for left in range(0,n,batch):
        sl=slice(left,min(left+batch,n));q=f.index[sl]
        rows=np.arange(len(q))[:,None];t=np.tile(ix,len(q))
        header0=temp/f'batch{left}.json';packet=header0.with_suffix('.npz')
        if header0.exists():
            doc=json.loads(header0.read_bytes())
            assert doc['inputs']==sha(header)
            x=data(packet,doc['stored'],['column','ids','support'])
            scores[sl]=x['column'];nominees[sl]=x['ids'];concentration[sl]=x['support']
        else:
            request=NS(idx=np.repeat(q,S).astype('i4'),t=t)
            raw=bridge(engine,h,request)
            selected,local,_,_=shortlist(raw.reshape(len(q),S,2,46))
            featured=summary(local.astype('f2'))
            position=np.full((len(q),S),32,'i1')
            position[rows,selected]=np.arange(32,dtype='i1')
            profile=np.repeat(featured,S,axis=0)
            values=landscapes(models,raw,prior.prior[t],position.ravel(),profile,threads)
            assert np.isfinite(values).all()
            scores[sl]=values.reshape(len(q),S,len(COLUMNS))
            nominees[sl]=selected
            concentration[sl]=featured[:,0]
            del values,profile,raw
            atomic(packet,lambda stream:np.savez(stream,column=scores[sl],ids=nominees[sl],support=concentration[sl]))
            record(header0,dict(inputs=sha(header),stored=sha(packet),begin=left,stop=sl.stop))
        restored[str(left)]=sha(header0)
        if left%(batch*8)==0:log('projected',year,left,n,round(time.monotonic()-start,2))
    assert np.isfinite(scores).all()
    # Labels and addresses are absent. Preserve compact top lists here
    # for recovery, with dense all-target fields accessible in scratch.
    keys=range(len(COLUMNS));short={}
    for j,k in enumerate(COLUMNS):
        short[k]=np.argpartition(-scores[:,:,j],31,axis=1)[:,:32].astype('i2')
    summary0=home/'nominations.npz'
    atomic(summary0,lambda stream:np.savez_compressed(stream,index=f.index,axis=d.axis,source=nominees,**short))
    terminal=home/'receipt.json';record(terminal,dict(design=sha(header),batch=batch,rows=n,parts=restored,
          registration=sha(summary0),elapsed=time.monotonic()-start,checksum=digest(scores),columns=len(COLUMNS)))
    log('issued',year,sha(terminal),round(time.monotonic()-start,1))
def run():
    p=argparse.ArgumentParser();p.add_argument('policy',choices=list(MARK));p.add_argument('year',choices=[END,FUTURE],type=int)
    p.add_argument('--batch',type=int,default=176)
    c=p.parse_args();torch.set_num_threads(1)
    root,temp=folder(os.environ['UNIT'])
    for q in(root,temp):q.mkdir(exist_ok=True,parents=True)
    d=registered();b=reopen_rows(d);allow,mask=choose(d,b,c.policy)
    models,evidence=load_all(mask)
    threads=int(os.environ['THREADS']);engine=prepare(d,temp,threads)
    # Actual owner assignments for the later roster. Earlier libraries
    # use the original deterministic chemistry-only partition operator.
    d.group=b.group;d.available=b.available
    graph0=graphing.graph(c.year,d,graphing.build(temp))
    graph_file=root/'library.npz'
    body=dict(peer=graph0.neighbor,weights=graph0.weight,owner=graph0.representative,library=graph0.library)
    atomic(graph_file,lambda stream:np.savez_compressed(stream,**body))
    card=dict(operators=graphing.implementation(),manifest=sha(graph_file),digest={k:digest(v)for k,v in body.items()},
           setup=graph0.proof,owner_input='submitted'if c.year==FUTURE else'chemical groups',outcomes=0)
    with threadpool_limits(limits=1,user_api='blas'):
        emit(c.year,d,b,allow,engine,models,evidence,card,threads,c.batch,root,temp)
if __name__=='__main__':run()
