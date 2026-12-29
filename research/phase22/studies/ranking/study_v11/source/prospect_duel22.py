"""Year-ordered nomination, direct assay likelihood and pairwise competition.

Historical models operate only on ligand and receptor evidence known before
the study year. The contemporary receptor representation is static. Neither
staged memberships nor new observation addresses are used to define the
training distribution. Held historical checks are reported separately.
"""
from prospect_social22 import *
import pickle,gc,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from threadpoolctl import threadpool_limits
from scipy.special import expit,log_expit
from concurrent.futures import ThreadPoolExecutor
AGG='35733225af1bd55e0e3426ef9f975dbbbdc706de91362c87db5240e9f6bd99b6'
def plan(name):
    parts=name.split('_')
    if parts[0]not in ('single','collective'):raise ValueError(name)
    joint=parts[0]=='collective'
    preset=dict(name=name,joint=joint,transfer='real',stop=END,seed=29803,
        single=9,iterations=162,leaf=27,rate=.109,weight=1.,decay=24.,peers=True,trials=True)
    options=dict(held=dict(stop=END-1),no=dict(transfer='no'),
               shuffled=dict(transfer='shuffled'),temporal=dict(decay=3.,iterations=215,weight=1.75),
               wide=dict(leaf=47,iterations=225,rate=.090,seed=33608),
               relations=dict(peers=False),solo=dict(trials=False))
    if len(parts)>1:preset.update(options[parts[1]])
    return NS(**preset)
def graph(d,c):
    base=d.protein
    assert base.shape==(S,720)
    z=np.arange(S)
    if c.transfer=='shuffled':
        rng=np.random.default_rng(18801)
        census=np.bincount(d.t[d.year<START],minlength=S)
        for j in np.array_split(np.argsort(census,kind='stable'),24):z[j]=rng.permutation(j)
    if c.transfer=='no':return {}
    cards={}
    fields=dict(sequence=(0,256),domains=(256,640),function=(640,720))
    for label,(i,j)in fields.items():
        y=base[z,i:j]
        y=y/np.linalg.norm(y,axis=1,keepdims=True).clip(1.e-6)
        relation=np.ascontiguousarray(y@y.T,dtype='f')
        np.fill_diagonal(relation,0.)
        cards[label]=relation
    return cards
def ordinal(s):
    out=np.empty_like(s)
    out[np.arange(len(s))[:,None],np.argsort(-s,axis=1,kind='stable')]=np.arange(s.shape[1])
    return out
def columns(b,matrix,c,sl):
    # Shortlists for learning and application are derived identically.
    a=b.features[sl].astype('f')
    n=len(a);peer=b.peers[sl].astype('f')
    ids=b.ids[sl].astype('i4')
    if not c.joint:
        ids[:,64:]=-1
        peer.fill(0.)
    good=ids>=0
    t=ids.clip(min=0)
    wide=np.zeros((n,80,64),'f')
    wide[:,:64]=a
    score=np.expm1(wide[:,:,0])/500.
    mass=np.expm1(wide[:,:,8])/500.
    weak=np.expm1(wide[:,:,37])/500.
    guide=score+.48*mass
    if c.joint:guide=guide+.70*peer[:,:,3]+.27*peer[:,:,5]+.20*peer[:,:,4]
    # Keep historical anchor in first position. All other nominees sorted
    # by their aggregate evidence, without consulting the forecast labels.
    guide[:,0]+=10.;guide[~good]=-1.
    p=np.argsort(-guide,axis=1,kind='stable')[:,:16]
    assert (p[:,0]==0).all()
    ii=np.arange(n)[:,None]
    idx=ii,p
    target=ids[idx];local=target.clip(min=0)
    prior=b.context[local]
    values=[wide[idx]]
    if c.joint and c.peers:values.append(peer[idx])
    values.append(prior)
    # The sixteen highest-pressure competitors are also the design points
    # for distinct biology channels. Self-links are excluded.
    active=mass[idx];negative=weak[idx];net=score[idx]
    shared=(target[:,:,None]>=0)&(target[:,None,:]>=0)
    if c.joint:
        supporters=.5*peer[idx][:,:,3]+.5*peer[idx][:,:,5]
    else:supporters=net
    lower=np.eye(16,dtype=bool)[None,:,:]
    def aggregate(p):
        y=p/(p.sum(1,keepdims=True)+.00001)
        return y[:,None,:]
    vi=[]
    for _,z in matrix.items():
        x=z[local[:,:,None],local[:,None,:]]
        m=np.where(shared&(~lower),np.maximum(0.,x),0.)
        vi.extend([m[:,:,0],m.max(2),np.sum(m*aggregate(active),2),np.sum(m*aggregate(negative),2),
                 (m>.18).sum(2),np.sum(m*aggregate(supporters),2),
                 np.max(m*aggregate(active),2),np.max(m*aggregate(negative),2)])
    if vi:values.append(np.stack(vi,2).astype('f'))
    latent=[net,active,negative,wide[idx][:,:,6],wide[idx][:,:,35],wide[idx][:,:,10],wide[idx][:,:,39],
            wide[idx][:,:,22],wide[idx][:,:,23],prior[:,:,0],prior[:,:,8]]
    if c.joint and c.peers:latent+=[peer[idx][:,:,3],peer[idx][:,:,5],peer[idx][:,:,8],peer[idx][:,:,44]]
    for x in latent:
        x=np.where(target<0,-100.,x)
        top=x.max(1,keepdims=True)
        values.append(np.stack([top-x,x-x[:,:1],np.broadcast_to(top,x.shape)],2))
    result=np.concatenate(values,2).astype('f')
    result[target<0]=0.
    assert np.isfinite(result).all()
    return target,result
def answers(b,d,target):
    yr=b.date;assert yr<FUTURE
    f=b.info;sel=f.observed
    assert np.all(d.year[sel]==yr)
    address=d.i[sel].astype('i8')*S+d.t[sel]
    assert (np.diff(address)>0).all()
    tested=f.index[:,None].astype('i8')*S+target
    ix=np.minimum(np.searchsorted(address,tested),len(address)-1)
    return np.where((tested==address[ix])&(target>=0),d.y[sel][ix],0).astype('i1')
def prepare(year,s,d,c,table,temp):
    b=unpack_annual(year,s,d)
    packet=temp/f'{year}.npz';card=packet.with_suffix('.json')
    spec=dict(source=s.proof[str(year)],config=vars(c),code=sha(Path(__file__)))
    if packet.is_file()and card.is_file():
        m=json.loads(card.read_bytes());assert m['protocol']==spec and sha(packet)==m['packet']
        return m
    parts=[columns(b,table,c,slice(j,j+448))for j in range(0,len(b.q),448)]
    targets=np.vstack([x[0]for x in parts])
    x=np.vstack([x[1]for x in parts]).astype('f2');del parts
    assert np.isfinite(x).all()
    arrays=dict(ids=targets,vectors=x)
    if year<FUTURE:arrays['labels']=answers(b,d,targets)
    atomic(packet,lambda out:np.savez(out,**arrays))
    doc=dict(protocol=spec,rows=len(x),features=x.shape[-1],packet=sha(packet),fields={k:digest(v)for k,v in arrays.items()})
    record(card,doc);log('rows',year,len(x),x.shape[2])
    return doc
def combine(d,c,source,temp):
    t=time.time();location=readout(source,d)
    assert location.digest==AGG
    table=graph(d,c)
    with ThreadPoolExecutor(max_workers=9)as pool:
        tasks={pool.submit(prepare,y,location,d,c,table,temp):y for y in range(FUTURE,START-1,-1)}
        docs={str(tasks[done]):done.result()for done in as_completed(tasks)}
    log('materialized',round(time.time()-t,1))
    return dict(input=AGG,policy=vars(c),cohorts=docs,calendar=d.pin,program=sha(Path(__file__)),
          engine=sha(Path(__file__).with_name('prospect_social22.py')),relationships={k:digest(v)for k,v in table.items()})
def packet(temp,year,protocol):
    doc=protocol['cohorts'][str(year)]
    return data(temp/f'{year}.npz',doc['packet'],doc['fields'])
def relative(x):
    diff=x-x[:,:1]
    direct=np.asarray([0,1,3,5,6,8,9,10,13,14,15,16,17,18,19,21,22,23,30,32,33,35,37,39,42,48,52])
    lhs=x[:,:,direct]
    rhs=np.broadcast_to(lhs[:,:1],lhs.shape)
    return np.concatenate([diff,lhs,rhs],axis=2)
def sample(temp,year,mode,c,protocol):
    d=packet(temp,year,protocol)
    y=d['labels'];t=d['ids'];x=d['vectors']
    ok=t>=0
    assert (ok[:,0]).all()
    if mode=='conditional':
        use=ok&(y!=0);label=y>0
        w=np.ones(y.shape,'f')
    elif mode=='versus':
        label=y>0
        use=ok&(label!=label[:,:1])
        x=relative(x)
        w=np.where((y<0)|(y[:,:1]<0),1.38,1.)
    else:
        use=ok&(np.arange(y.shape[1])<c.single)
        label=(y>0)if mode=='direct'else y!=0
        w=np.where(y<0,c.weight,1.)
    if mode=='versus':
        degree=use.sum(1,keepdims=True).clip(min=1)
        w=w/degree**.63
    if mode=='conditional':
        w=w/(use.sum(1,keepdims=True).clip(min=1)**.41)
    w=np.asarray(w*np.exp((year-c.stop)/c.decay),dtype='f')
    return x[use],label[use].astype('i4'),w[use]
def cases(temp,name,c,protocol):
    data0=[sample(temp,y,name,c,protocol)for y in range(START,c.stop+1)]
    x,y,w=[np.concatenate(v)for v in zip(*data0)];del data0
    x=x.astype('f8');w/=w.mean()
    assert np.isfinite(x).all()and np.isfinite(w).all()
    return x,y,w
def fit(temp,name,home,protocol,c):
    file=home/(name+'.pkl')
    receipt=home/(name+'.json')
    if receipt.is_file():
        rec=json.loads(receipt.read_bytes())
        assert rec['origin']==sha(home/'inputs.json')and rec['model']==sha(file)
        # Only reopen a private fit after checking its input and model receipts.
        with file.open('rb')as f:return pickle.load(f),sha(receipt)
    x,y,w=cases(temp,name,c,protocol);start=time.time()
    log('fit',name,len(y),int(y.sum()),x.shape[1])
    model=HGB(learning_rate=c.rate,max_iter=c.iterations,max_leaf_nodes=c.leaf,
            l2_regularization=2.65,max_bins=112,min_samples_leaf=44,early_stopping=False,random_state=c.seed)
    model.fit(x,y,sample_weight=w)
    seconds=time.time()-start
    assert model.n_iter_==c.iterations
    atomic(file,lambda out:pickle.dump(model,out,protocol=5))
    record(receipt,dict(mode=name,model=sha(file),origin=sha(home/'inputs.json'),
        observations=len(y),positive=int(y.sum()),width=x.shape[1],elapsed=seconds,
        sklearn=sklearn.__version__,iterations=c.iterations))
    log('learned',name,round(seconds,2),sha(file))
    return model,sha(receipt)
def predict(m,d,key):
    raw=d['vectors']
    z=(relative(raw)if key=='versus'else raw)
    chosen=d['ids']>=0;out=np.full(chosen.shape,-24.,'f')
    out[chosen]=m.decision_function(z[chosen].astype('f8')).astype('f')
    if key=='versus':out[:,0]=0.
    assert np.isfinite(out).all()
    return out
def mix(s,ids):
    a=s['direct'];o=s['observed'];r=s['conditional'];u=s['versus']
    result={}
    pred=log_expit(a)
    derived=log_expit(o)+log_expit(r)
    blend=np.logaddexp(pred,derived)-np.log(2.)
    result.update(direct=a,tested=o,response=derived,likelihood=blend,
                  contest=.58*(blend-blend[:,:1])+.42*u,
                  duel=.40*(pred-pred[:,:1])+.60*u,
                  combined=.38*(pred-pred[:,:1])+.25*(derived-derived[:,:1])+.37*u)
    return {k:np.where(ids>=0,v,-np.inf)for k,v in result.items()}
def evaluate(d,c,q,outcomes,protocol,temp,home):
    z=packet(temp,FUTURE,protocol)
    y=packet(temp,END,protocol)if c.stop<END else None
    ordered=mix(outcomes[FUTURE],z['ids'])
    results={};diagnostic={}
    def order(v):
        t=z['ids']
        rows=np.arange(len(t))[:,None]
        indices=t[rows,np.argsort(-v,axis=1,kind='stable')[:,:10]]
        return np.where(indices>=0,d.axis[indices.clip(min=0)],-1).astype('i2')
    top=np.stack([order(v)for v in ordered.values()],1)
    assert top.shape==(len(d.q),len(ordered),10)
    trace={}
    keys=list(outcomes[FUTURE])
    for year,v in outcomes.items():
        x=z if year==FUTURE else y
        trace[str(year)]={k:digest(a)for k,a in v.items()}
        if year==FUTURE:continue
        query=frame(d,year)
        ix=query.observed
        true=np.bincount(np.searchsorted(query.index,d.i[ix]),weights=d.y[ix]>0,minlength=len(query.index))
        valid=true>0
        for name,score in mix(v,x['ids']).items():
            a=np.argsort(-score,axis=1,kind='stable')[:,:10]
            observations=x['labels'][np.arange(len(a))[:,None],a]
            ok=observations>0
            ap=((ok*ok.cumsum(1))/np.arange(1,11)).sum(1)/true.clip(min=1.)
            diagnostic[name]=dict(positive=int(valid.sum()),map10=float(ap[valid].mean()),a1=int(ok[:,0].sum()),
                 w1=int((observations[:,0]<0).sum()),a10=int(ok.sum()),w10=int((observations<0).sum()))
    receipt=home/'final.npz';book=home/'forecast.json'
    data0=dict(q=d.q,axis=d.axis,order=top,ids=np.where(z['ids']>=0,d.axis[z['ids'].clip(min=0)],-1).astype('i2'),
          scores=np.stack([outcomes[FUTURE][k]for k in keys],2))
    atomic(receipt,lambda f:np.savez_compressed(f,**data0))
    record(book,dict(source=sha(Path(__file__)),models=q,script=sha(home/'inputs.json'),
          outputs=trace,archive=sha(receipt),maps={k:digest(v)for k,v in data0.items()},
          rules=list(ordered),keys=keys,validated=diagnostic,shape=top.shape,job=os.environ['PBS_JOBID'],
          release=os.environ['REL'],name=c.name,short=int((top[:,:,9]<0).sum())))
    log('complete',c.name,sha(book),receipt.stat().st_size,'short',int((top[:,:,9]<0).sum()))
def run():
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('name')
    args=parser.parse_args();config=plan(args.name)
    home,temp=folder(os.environ['UNIT'])
    for z in (home,temp):z.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);d=registered()
    with threadpool_limits(limits=1):
        protocol=combine(d,config,args.source,temp)
    record(home/'inputs.json',protocol)
    models={};values={year:{}for year in ([END,FUTURE]if config.stop<END else[FUTURE])}
    with threadpool_limits(limits=int(os.environ['THREADS']),user_api='openmp'):
        for mode in ('conditional','versus','observed','direct'):
            tree,receipt=fit(temp,mode,home,protocol,config)
            models[mode]=receipt
            for year in values:values[year][mode]=predict(tree,packet(temp,year,protocol),mode)
            del tree;gc.collect()
    evaluate(d,config,models,values,protocol,temp,home)
if __name__=='__main__':run()
