"""Fixed-dose context perturbations for two annual receiver models.

All input forecasts are locked before the context experiment. Each owner
receives exactly 24 other owners, selected before loading outcomes. Smaller
libraries use complete owner partitions, including all aliases. The
analogue-removal arm reselects neighbours below the specified threshold,
while preserving the original library prevalence control.
"""
from surface_compare22 import *
from scipy.sparse import csr_matrix
import ctypes,subprocess,hashlib,argparse

INPUT_RECEIPT='82c9217d15ac2f17f1af6f5a2fc398d786a015062c3486d0f0039bf1637f68ed'
CONTEXTS=('full','far','small_1','medium_1','small_2','medium_2','small_3','medium_3')
K0=24
def Engine(temp):
    p=Path(__file__).with_name('clock_context22.cpp')
    library=temp/'clock_context.so'
    subprocess.run(['g++','-std=c++17','-ffp-contract=off','-O3','-march=native','-fopenmp',
            '-shared','-fPIC',str(p),'-o',str(library)],check=True)
    obj=ctypes.CDLL(str(library));i,v=ctypes.c_int,ctypes.c_void_p
    obj.contexts.argtypes=[i,i,i,v,v,v,v];obj.contexts.restype=i
    return obj
def inputs(d,year,study,base='rkPairTimeA'):
    home,scratch=folder(base)
    receipt=home/'receipt.json';assert sha(receipt)==INPUT_RECEIPT
    meta=json.loads(receipt.read_bytes())
    assert d.pin==meta['calendar']and meta['program']==sha(Path(__file__).with_name('surface_compare22.py'))
    declarations=home/('difference'+str(year)+'.json.gz')
    assert sha(declarations)==meta['seals'][str(year)]
    desc=json.loads(gzip.decompress(declarations.read_bytes()))
    name=study+str(year)
    case=home/name
    forecasts=case/'scores.json'
    assert sha(forecasts)==desc['headers'][study]['header']
    claims=json.loads(forecasts.read_bytes())
    seal0=case/'sealed.json';assert sha(seal0)==claims['proof']
    model=json.loads(seal0.read_bytes())
    assert not model['import_labels']and model['year']==year and model['procedure']==study
    origin=model['origin'];clock=origin['clock']
    assert clock==2022 and origin['donors']['exposures']==0
    q=frame(d,year).index
    section=data(scratch/(name+'.npz'),claims['digest'],['expect','broad','message_real'])
    for k,a in section.items():assert digest(a)==model['surfaces'][k]
    original=folder(origin['tag'])[0]/'library.npz'
    net=data(original,origin['signed'],['peer','weights','library','owner'])
    assert digest(net['peer'])==model['net']['links'] and digest(net['weights'])==model['net']['raw']
    EQ(net['owner'][net['owner']],net['owner'])
    assert section['expect'].shape==(len(q),S)
    assert digest(stable(section['expect']))==model['orders']['expect']
    assert digest(stable(section['message_real']))==model['orders']['message_real']
    return NS(x=section['expect'],broad=section['broad'],joint=section['message_real'],q=q,year=year,
       owner=net['owner'],library=net['library'],peer=net['peer'],weight=net['weights'][:,:,0],model=study,
       source=dict(model=origin['model'],query=origin['signed'],registered=claims['proof'],issued=claims['digest'],
           formula=model['net']['formula'],year=year,fit_clock=clock,scope=origin['scope']['setting']))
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
        for seed in range(3):
            rng=np.random.default_rng(25417+seed*11000+int(tag)*71+z.year)
            order=rng.permutation(m)
            for j,minimum in enumerate((96,384)):
                target=max(1,round(m/minimum))
                for k,chunk in enumerate(np.array_split(order,target)):
                    assert len(chunk)>K0
                    group[2+2*seed+j,chunk]=k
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
def graph(d,z,link,which):
    i=CONTEXTS.index(which);ids=link.part[i]
    lab,code=np.unique(ids,return_inverse=True);code=code.ravel()
    sizes=np.bincount(code[link.owners])
    assert sizes.min()>K0
    real=link.peer[i];strength=link.weight[i]
    weight=softmax(22.*strength,axis=1)
    if which=='full':assert digest(weight)==z.source['formula']
    n=len(z.q)
    rng=np.random.default_rng(1177+z.year+i*173)
    replacement=np.empty_like(real)
    # Exact count and simplex weights are retained across the matched
    # random-peer diagnostic, with no self-donations.
    for j in range(len(lab)):
        index=link.owners[code[link.owners]==j]
        m=len(index)
        for where,k in enumerate(index):
            a=rng.choice(m-1,K0,replace=False)
            replacement[k]=index[a+(a>=where)]
    replacement=replacement[z.owner]
    def linear(peers):
        assert np.all(peers!=z.owner[:,None])and np.all(code[peers]==code[:,None])
        return csr_matrix((weight.ravel(),peers.ravel(),np.arange(0,(n+1)*K0,K0)),shape=(n,n))
    proof=dict(links=digest(real),values=digest(strength),parts=digest(ids),control=digest(replacement),
        libraries=len(lab),owners=len(link.owners),smallest=int(sizes.min()),largest=int(sizes.max()),
        mean=float(strength[:,0].mean()),below=int((strength[:,0]<.50).sum()),policy=which)
    return NS(ids=ids,operator=linear(real),shuffle=linear(replacement),group=code,size=sizes,sim=strength,peer=real,
       w=weight,owner=z.owner,reps=link.owners,n=n,proof=proof)
def protocol(z,link,kind,threads):
    net=graph(None,z,link,kind)
    p=normalized(z.x)
    # Preserve the exact pre-normalization receptor ordering on boundary ties.
    baseline=stable(z.x)
    row=np.arange(net.n)[:,None]
    output={'solo':baseline}
    scalar={}
    prior=np.empty_like(p)
    for block in range(len(net.size)):
        chosen=net.reps[net.group[net.reps]==block]
        which=np.flatnonzero(net.group==block)
        prior[which]=(p[chosen].sum(0,dtype='f8')-p[net.owner[which]])/(len(chosen)-1)
    assert prior.min()>-1.e-8
    def mix(msg):
        a=normalized(msg*((.002+msg)/(.002+prior))**.25)
        return .7*a+.3*normalized(np.sqrt(p*a))
    def emit(label,full):
        assert full.shape==p.shape and np.isfinite(full).all()
        output[label]=stable(full)
    msg=net.operator@p
    trusted=mix(msg)
    standard=.35*p+.65*trusted
    emit('message',standard)
    if kind=='full':EQ(output['message'],stable(z.joint))
    weight=net.w
    s=net.sim
    entropy=lambda x:-(x*np.log(x+1.e-12)).sum(1)
    prob=expit(z.broad)
    def confidence(prefix,a,top):
        first=a[row,top[:,:10]]
        scalar[prefix+'_best']=first[:,0]
        scalar[prefix+'_gap']=first[:,0]-first[:,1]
        scalar[prefix+'_cover']=first.sum(1)
        scalar[prefix+'_power']=(a*a).sum(1)
        scalar[prefix+'_spread']=entropy(a)
        scalar[prefix+'_known']=prior[row,top[:,:1]].ravel()
        scalar[prefix+'_sign']=prob[row,top[:,:1]].ravel()
    confidence('self',p,baseline)
    confidence('shared',standard,output['message'])
    peak=z.x.max(1)
    neighbor_risk=prob[row,baseline[:,:1]].ravel()
    scalar['activity']=peak;scalar['score']=z.x.sum(1)
    scalar['similarity']=s[:,0];scalar['fourth']=s[:,3];scalar['twelfth']=s[:,11]
    scalar['last']=s[:,-1];scalar['mean']=s.mean(1)
    scalar['strong']=(s>=.5).sum(1);scalar['concentration']=(weight*weight).sum(1)
    scalar['exposure']=entropy(weight);scalar['size']=net.size[net.group]
    scalar['overlap']=np.sqrt(msg*p).sum(1)
    scalar['distance']=np.abs(msg-p).sum(1)
    scalar['unanimous']=msg.max(1);scalar['cohort']=entropy(msg)
    a=baseline[:,0];b=output['message'][:,0]
    nearest=a[net.peer]
    scalar['self_majority']=(nearest==a[:,None]).sum(1)
    scalar['proposed_majority']=(nearest==b[:,None]).sum(1)
    scalar['self_voted']=msg[np.arange(net.n),a]
    scalar['mutual']=p[np.arange(net.n),b]
    scalar['agreement']=(a==b)
    scalar['self_votes']=(weight*(nearest==a[:,None])).sum(1)
    scalar['proposed_votes']=(weight*(nearest==b[:,None])).sum(1)
    scalar['shift']=(baseline!=output['message']).sum(1)
    scalar['set_change']=10-(baseline[:,:,None]==output['message'][:,None,:]).any(2).sum(1)
    c=net.peer
    scalar['assay_mean']=(peak[c]*weight).sum(1)
    scalar['sign_mean']=(neighbor_risk[c]*weight).sum(1)
    scalar['assay_peak']=peak[c].max(1)
    scalar['incident']=p[np.arange(net.n),nearest[:,0]]
    scalar['lead_strength']=peak[c[:,0]]
    emit('strong',.12*p+.88*trusted)
    emit('conservative',.68*p+.32*trusted)
    emit('geometry',.35*p+.65*normalized(np.sqrt(p*msg)))
    emit('sharp',.35*p+.65*normalized(msg**1.55))
    emit('signed',standard*(.16+prob)**.36)
    emit('bare',.35*p+.65*msg)
    emit('weak',.35*p+.65*trusted*(.16+prob)**.55)
    emit('unrelated',.35*p+.65*mix(net.shuffle@p))
    trust=(.27+.55*np.clip((s[:,0]-.21)/.40,0.,1.))[:,None]
    emit('attenuate',(1.-trust)*p+trust*trusted)
    # Prefer chemically aligned peers who have a specific observation
    # profile and a concentrated posterior. Preserve total message mass.
    evidence=(peak+.05)**.5*(scalar['self_best']+.04)**.35
    weighed=normalized(weight*evidence[c])
    op=csr_matrix((weighed.ravel(),c.ravel(),np.arange(0,(net.n+1)*K0,K0)),shape=(net.n,net.n))
    experienced=op@p
    emit('support',.35*p+.65*mix(experienced))
    scalar['success']=np.sqrt(experienced*p).sum(1)
    scalar['specific']=experienced.max(1)
    scalar['support_gap']=np.abs(experienced-msg).sum(1)
    one=np.column_stack(list(scalar.values())).astype('f')
    assert np.isfinite(one).all()
    return NS(ids=output,x=one,names=list(scalar),proof=net.proof)
def stage(d,year,tags,context,root,temp,threads,engine):
    z=inputs(d,year,tags[0])
    before=time.time()
    link=links(d,z,engine,threads)
    log('graph',year,len(z.q),link.proof['excluded'],round(time.time()-before,2))
    fields={}
    for i,study in enumerate(tags):
        if i:
            v=inputs(d,year,study)
            for key in ('owner','peer','weight','q','library'):EQ(getattr(z,key),getattr(v,key))
            z=v
        for label in context:
            t=time.time();run=study+'_'+str(year)+'_'+label
            p=protocol(z,link,label,threads)
            target=root/(run+'.npz')
            atomic(target,lambda f:np.savez_compressed(f,q=z.q,axis=d.axis,x=p.x,**p.ids))
            meta=dict(file=sha(target),history=z.source,policy=p.proof,query=digest(z.q),clock=year,
                source=sha(Path(__file__)),field=digest(p.x),columns=p.names,tables={k:digest(a)for k,a in p.ids.items()},
                exposure=0)
            card=root/(run+'.json');record(card,meta)
            fields[run]=sha(card)
            log('sealed',run,fields[run],round(time.time()-t,1))
            del p
            gc.collect()
    return dict(profile=link.proof,contacts=fields)
def main():
    args=argparse.ArgumentParser()
    args.add_argument('--studies',nargs='+',default=['Dated','Guard'],choices=['Dated','Guard'])
    args.add_argument('--contexts',nargs='+',choices=CONTEXTS,default=list(CONTEXTS))
    cfg=args.parse_args()
    threads=int(os.environ['THREADS']);torch.set_num_threads(1)
    d=registered();root,temp=folder(os.environ['UNIT'])
    for path in (root,temp):path.mkdir(exist_ok=True,parents=True)
    b=reopen_rows(d)
    ledger=sha(Path(__file__).with_suffix('.cpp'))
    info=dict(assignment=b.registration,clock=2022,labels=0,targets=S,control=d.pin,selection=vars(cfg),
        source=sha(Path(__file__)),backend=ledger,provenance=INPUT_RECEIPT,release=os.environ['REL'],job=os.environ['PBS_JOBID'])
    del b
    record(root/'input.json',info)
    engine=Engine(temp)
    groups={}
    with threadpool_limits(limits=1,user_api='blas'):
        for y in (END,FUTURE):
            groups[y]=stage(d,y,cfg.studies,cfg.contexts,root,temp,threads,engine)
    finish=root/'issued.json'
    record(finish,dict(study=sha(root/'input.json'),groups=groups))
    log('complete',sha(finish))
if __name__=='__main__':main()
