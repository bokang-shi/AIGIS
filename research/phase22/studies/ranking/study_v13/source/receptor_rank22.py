"""First-study ranking with complete receptor-specific ligand searches.

The same 32 nominees enter all channel controls. Historical labels are
available only to the training and post-seal grading functions. Receiver
roles are never training examples. In Joint Prediction, support is
inferred from the submitted chemistry without sharing receptor outcomes.
"""
from receptor_top22 import *
import lightgbm as gb
import gzip
CLOCK={'A':[2024,2023],'B':[2012,2013,2014,2015,2016],'C':[2017,2018],'D':[2019,2020],'E':[2021,2022]}
def frames(d):
    mapping={};proof={}
    for key,years in CLOCK.items():
        home,temp=folder('rkScreen'+key)
        ledger=home/'frames.json';header=json.loads(ledger.read_bytes())
        assert header['schema']==code()and header['nreg']==d.n and header['evaluation_labels']==0
        assert set(header['yearly'])==set(map(str,years))
        for yy,v in header['yearly'].items():
            year=int(yy);path=home/(yy+'.json')
            assert sha(path)==v
            c=json.loads(path.read_bytes());assert c['schema']['controls']==d.pin
            assert c['schema']['design']==code()and c['clock']==year and c['panel']==WIDTH
            assert c['schema']['history']['receiver']==frame(d,year).control
            mapping[year]=NS(card=c,path=temp/(yy+'.npz'),receipt=v)
        proof['rkScreen'+key]=sha(ledger)
    return mapping,proof
def source(d,v,year):
    data0=data(v.path,v.card['packet'],v.card['digests'])
    for f,h in v.card['digests'].items():assert digest(data0[f])==h
    f=frame(d,year)
    EQ(data0['index'],f.index);EQ(data0['axis'],d.axis)
    assert data0['ids'].shape==(len(f.index),WIDTH)
    assert np.isin(data0['ids'],np.arange(S)).all()and(np.diff(np.sort(data0['ids'],axis=1),axis=1)>0).all()
    assert data0['prior'].shape==(S,34)
    return NS(**data0,date=year,info=f,columns=v.card['names'])
def context(d,z,model,policy,relation):
    n=len(z.index)
    size=WIDTH
    assert z.measurements.shape==(n,size,2,46)
    names=[]
    def transfer(name,x):
        assert x.shape[:2]==z.ids.shape and x.ndim==3
        names.extend([name+'_'+str(j)for j in range(x.shape[2])])
        return x.astype('f2',copy=False)
    def repeat(name,x):
        return transfer(name,np.broadcast_to(np.asarray(x,'f2'),(n,size))[:,:,None])
    a=z.measurements[:,:,0];w=z.measurements[:,:,1]
    full=policy!='similarity'
    selected=np.arange(46 if full else 25)
    groups=[transfer('active',a[:,:,selected]),transfer('weak',w[:,:,selected]),
            transfer('position',z.quantities)]
    if full:
        groups.extend([transfer('delta',a-w),transfer('history',z.prior[z.ids])])
    groups.append(repeat('choice',np.arange(size)[None,:]))
    def intensity(x):
        a=x.astype('f')
        mass=np.exp((a-a.max(1,keepdims=True))/.052)
        return mass/mass.sum(1,keepdims=True)
    act=a[:,:,20].astype('f');weak=w[:,:,20].astype('f')
    active=intensity(act);negative=intensity(weak)
    tested=intensity(np.maximum(act,weak));contrast=intensity(act-.30*weak)
    tables=dict(active=active,weak=negative,measured=tested,specific=contrast)
    for key,v in tables.items():
        groups.extend([repeat(key+'_mass',v),repeat(key+'_gap',v-v[:,:1]),repeat(key+'_focus',np.square(v).sum(1,keepdims=True))])
    if relation:
        for name,matrix in relation.items():
            out=np.empty((n,size,14),'f2')
            for l in range(0,n,1024):
                sl=slice(l,l+1024)
                ids=z.ids[sl]
                weight=np.maximum(0.,matrix[ids[:,:,None],ids[:,None,:]])
                values=[weight[:,:,0],weight[:,:,1],weight[:,:,2],weight.max(2),
                          (weight>.15).sum(2),(weight>.4).sum(2)]
                for v in tables.values():
                    m=weight*v[sl,None,:]
                    values.extend([m.sum(2),m.max(2)])
                out[sl]=np.stack(values,axis=2).astype('f2')
            groups.append(transfer(name,out))
    if policy in ('joint','joint_shuffle','joint_chemistry'):
        b=unpack_annual(z.date,model,d)
        EQ(b.q,z.index)
        row=np.arange(n)[:,None]
        links=b.links
        assert (b.owner[links]!=b.owner[:,None]).all()
        top=b.signs[:,:,0].astype('f')
        weight=np.exp((top-top[:,:1])/.068)
        weight=.3/links.shape[1]+.7*weight/weight.sum(1,keepdims=True)
        route=csr_matrix((weight.ravel(),(np.broadcast_to(row,links.shape).ravel(),links.ravel())),shape=(n,n))
        assert (route.diagonal()==0.).all()
        groups.append(transfer('neighbours',np.broadcast_to(top[:,None,:4],(n,size,4))))
        for key,value in {**tables,'winner':(act>=act.max(1,keepdims=True)),'eligible':np.ones_like(act)}.items():
            block=np.zeros((n,S),'f');block[row,z.ids]=value
            voted=(route@block)[row,z.ids]
            del block
            groups.extend([repeat('incoming_'+key,voted),repeat('surprise_'+key,voted-voted.max(1,keepdims=True)),
                           repeat('joint_'+key,np.sqrt(value*voted))])
        # Also ask whether earlier holistic nominations agree with the
        # exact receptor searches. These role-independent inputs are
        # available for every year prior to reading supervision.
        block=np.full((n,S),-1,'i2')
        i,j=np.nonzero(b.ids>=0);block[i,b.ids[i,j]]=j
        position=block[row,z.ids]
        groups.extend([repeat('holistic',position>=0),repeat('traditional',position)])
        src=b.peers[row,position.clip(min=0)]
        fields=np.where((position>=0)[:,:,None],src,0.)
        groups.append(transfer('library',fields[:,:,[1,3,4,5,7,8,9,13,17,19,25,29,31,34,39,42,45,46]]))
    matrix=np.concatenate(groups,axis=2)
    assert np.isfinite(matrix).all()and len(names)==matrix.shape[2]and len(set(names))==len(names)
    return np.ascontiguousarray(matrix),names
def link(policy,d):
    if policy in ('similarity','history','joint_chemistry'):return {}
    name='shuffled'if policy in ('shuffled','joint_shuffle')else'real'
    return graph(d,NS(transfer=name))
def roster(d,v,mode,raw,relation):
    z=source(d,v,mode)
    matrix,names=context(d,z,raw.policy,raw.approach,relation)
    ink=dict(ids=digest(z.ids),features=digest(matrix),frames=v.receipt,n=len(z.ids))
    return z,matrix,names,ink
def fit(task,cfg,train,width,y,weight,names,path):
    source=train.reshape(-1,width)
    labels=(y>0).astype('f')
    hyper=dict(objective='binary',num_threads=int(os.environ['THREADS']),metric='None',
      learning_rate=.077,num_leaves=29,feature_fraction=.76,max_bin=91,lambda_l2=6.,
      min_data_in_leaf=185,deterministic=True,force_col_wise=True,verbosity=-1,seed=973415)
    group=None
    target=labels
    steps=149
    if task=='weak':target=(y<0).astype('f')
    elif task=='rank':
        hyper.update(objective='lambdarank',lambdarank_norm=True,lambdarank_truncation_level=10,
                     seed=190352,num_leaves=19,min_data_in_leaf=126,learning_rate=.068)
        group=np.full(len(y),WIDTH,'i4')
        steps=138
    elif task!='active':raise KeyError(task)
    cases=gb.Dataset(source,label=target.ravel(),group=group,weight=np.repeat(weight,WIDTH),
                feature_name=names,free_raw_data=True)
    start=time.time()
    predictor=gb.train(hyper,cases,num_boost_round=steps)
    assert predictor.current_iteration()==steps
    binary=path/(task+'.txt.gz')
    atomic(binary,lambda stream:stream.write(gzip.compress(predictor.model_to_string().encode(),mtime=0)))
    card=path/(task+'.json')
    record(card,dict(options=hyper,objective=digest(target),weights=digest(weight),receptors=WIDTH,
        count=len(target),total=int(target.sum()),program=sha(Path(__file__)),model=sha(binary),
        steps=steps,seconds=time.time()-start,metadata=sha(path/'setup.json')))
    log('fitted',task,round(time.time()-start,2),sha(card))
    return predictor,sha(card)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('approach',choices=['similarity','history','full','shuffled','joint','joint_shuffle','joint_chemistry'])
    p.add_argument('--tasks',nargs='+',default=['active','rank'],choices=['active','weak','rank'])
    p.add_argument('--last',type=int,choices=[2022,2023],default=2022)
    p.add_argument('--weight',choices=['unit','time','series'],default='unit')
    cfg=p.parse_args();torch.set_num_threads(1)
    d=registered();mapping,proof=frames(d)
    policy=readout('rkGraphA',d)if cfg.approach.startswith('joint')else None
    if policy is not None:assert policy.digest==AGG
    root,_=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    train=None;count=sum(c.card['rows']for y,c in mapping.items()if y<=cfg.last)
    labels=np.empty((count,WIDTH),'i1')
    mass=np.ones(count,'f')
    compact={};ptr=0
    with threadpool_limits(limits=1,user_api='blas'):
        relation=link(cfg.approach,d)
        batch=NS(policy=policy,approach=cfg.approach)
        for year in range(START,cfg.last+1):
            z,x,cols,ink=roster(d,mapping[year],year,batch,relation)
            if train is None:
                names=cols
                train=np.empty((count,WIDTH,len(cols)),'f')
            assert names==cols
            selected=slice(ptr,ptr+len(z.ids))
            train[selected]=x
            truth0=answers(z,d,z.ids)
            labels[selected]=truth0
            if cfg.weight=='time':mass[selected]=np.exp((year-cfg.last)/4.)
            if cfg.weight=='series':
                example=d.group[z.index];valid=d.available[z.index]
                _,inv,size=np.unique(example,return_inverse=True,return_counts=True)
                mass[selected]=np.where(valid,size[inv.ravel()]**-.4,1.)
            ink.update(label=digest(truth0),nactive=int((truth0>0).sum()),nweak=int((truth0<0).sum()))
            compact[str(year)]=ink
            ptr+=len(z.ids)
            log('training',year,x.shape,ink['nactive'],ink['nweak'])
            del z,x
        assert ptr==count
        mass/=mass.mean()
        flow=dict(settings=vars(cfg),calendar=proof,source=sha(Path(__file__)),inputs=code(),catalogue=d.pin,
              version=gb.__version__,rows=count,features=names,periods=compact,
              priors={k:digest(v)for k,v in relation.items()},graph=AGG if policy else None,
              job=os.environ['PBS_JOBID'],release=os.environ['REL'],label_digest=digest(labels),supervision=cfg.last)
        record(root/'setup.json',flow)
        collection={}
        for task in cfg.tasks:
            collection[task]=fit(task,cfg,train,len(names),labels,mass,names,root)
            gc.collect()
        del train,labels,mass
        gc.collect()
        issued={}
        for year in range(cfg.last+1,FUTURE+1):
            z,x,cols,ink=roster(d,mapping[year],year,batch,relation)
            assert names==cols
            values=dict(ids=z.ids,axis=z.axis,index=z.index,prior=z.quantities[:,:,0])
            test=x.reshape(-1,len(cols)).astype('f')
            for task,(model,_)in collection.items():
                raw=model.predict(test,raw_score=True,num_threads=int(os.environ['THREADS'])).reshape(z.ids.shape)
                assert np.isfinite(raw).all()
                values[task]=raw.astype('f')
            path=root/(str(year)+'.npz')
            atomic(path,lambda f:np.savez_compressed(f,**values))
            ink.update(scores=sha(path),fields={k:digest(v)for k,v in values.items()},bytes=path.stat().st_size)
            issued[str(year)]=ink
            log('sealed',year,ink['scores'],ink['bytes'])
            del x,test,z
    output=root/'issue.json'
    record(output,dict(metadata=sha(root/'setup.json'),learning={k:v[1]for k,v in collection.items()},
        scores=issued,cutoff=cfg.last,projection_signs=0))
    log('complete',sha(output))
if __name__=='__main__':run()
