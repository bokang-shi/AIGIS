"""Address-only evaluation of a learned opponent outside the candidate slate.

Each queried receptor gets its own counterfactual position in the fixed
16-member panel, retaining the strongest 15 nominees. Features depend on
its identity, its ligand, the pre-existing panel and, for Joint, the
unlabelled library. The evaluation's other addresses cannot change an
individual receptor projection. Signed labels are opened only by a separate
graded reader, after all unary and pair forecasts have been serialized.
"""
from prospect_oppose22 import *
from contest_late22 import PINS
from prospect_duel22 import graph,columns
import itertools
PACK='b5e1e08c5644c21125402e85739d178590a2d63880206d7dc9493fce9c675aa1'
UNSIGNED='8932cdf8959ec6d631919d26e0b041e67d763bb18f9d11604d0bbb2389c8a702'
INCUMBENT='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
EQ=np.testing.assert_array_equal
def links(x):
    q,t=x
    assert np.all(np.diff(q.astype('i8')*S+t)>0)
    off=np.r_[0,np.flatnonzero(np.diff(q))+1,len(q)]
    # All measured pairs, regardless of sign agreement. A downstream
    # audit will subset these by the actual signs without model access.
    out=[]
    for size in np.unique(np.diff(off)):
        if size<=1:continue
        loc=off[:-1][np.diff(off)==size]
        left,right=np.triu_indices(size,1)
        out.append(np.stack([loc[:,None]+left,loc[:,None]+right],2).reshape(-1,2))
    ab=np.vstack(out);ab=ab[np.lexsort((ab[:,1],ab[:,0]))].astype('i4')
    assert np.all(q[ab[:,0]]==q[ab[:,1]])and np.all(t[ab[:,0]]<t[ab[:,1]])
    return ab
def contacts(d,b,role):
    if b.date==END:
        assert role=='measure'
        query=b.info.index
        q=np.searchsorted(query,d.i[b.info.observed])
        t=d.t[b.info.observed]
    else:
        base=Path(os.environ['XXII'])/'inputs/ranking'
        if role=='measure':
            z=data(base/'unsigned.npz',PACK,['gaps'])
            code=z['gaps'].astype('i8').cumsum();assert digest(code)==UNSIGNED
        else:
            index={'ind':0,'joint':1}[role]
            z=data(base/'lists.npz',INCUMBENT,['target','q','axis'])
            EQ(z['q'],d.q);EQ(z['axis'],d.axis)
            code=np.sort((d.q[:,None].astype('i8')*2637+z['target'][:,index]).ravel())
            assert np.all(np.diff(code)>0)
        a,h=np.divmod(code,2637)
        q=np.searchsorted(d.q,a);t=np.searchsorted(d.axis,h)
        EQ(d.q[q],a);EQ(d.axis[t],h)
    return q.astype('i4'),t.astype('i4')
def retrieve(name,key):
    root,temp=folder(name)
    p=root/('forecast.json'if key=='base'else'estimates.json')
    assert sha(p)==PINS[name]
    m=json.loads(p.read_bytes())
    protocol=root/('inputs.json'if key=='base'else'training.json')
    assert sha(protocol)==m['script'if key=='base'else'procedure']
    models={}
    for tag,h in m['models'].items():
        src=root/(tag+'.json')
        assert sha(src)==h
        doc=json.loads(src.read_bytes())
        binary=src.with_suffix('.pkl')
        assert sha(binary)==doc['model'if key=='base'else'weight']
        assert doc['origin'if key=='base'else'source']==sha(protocol)
        with binary.open('rb')as f:models[tag]=pickle.load(f)
    cfg=json.loads(protocol.read_bytes())
    return NS(base=root,storage=temp,proof=m,settings=cfg,boosters=models)
def fit_handles(primary,contest,annual,d,side):
    t=annual.date
    single=retrieve(primary,'base')
    rival=retrieve(contest,'pairs')
    assert single.settings['input']==rival.settings['graph']==AGG
    assert single.settings['calendar']==rival.settings['calendar']==d.pin
    assert sha(Path(__file__).with_name('prospect_duel22.py'))==single.proof['source']
    assert sha(Path(__file__).with_name('prospect_oppose22.py'))==rival.proof['source']
    one=NS(**single.settings['policy']);two=NS(**rival.settings['design'])
    assert one.stop==two.stop==t-1 and one.joint==two.joint==side
    assert max(map(int,rival.settings['records']))<t
    assert twin(single,rival,t)
    rec=single.settings['cohorts'][str(t)]
    z=data(single.storage/f'{t}.npz',rec['packet'],['vectors','ids'])
    for label,v in z.items():assert digest(v)==rec['fields'][label]
    diag=rival.proof['forecasts'][str(t)]
    packet=data(rival.base/f'issue_{t}.npz',diag['file'],diag['fields'])
    for key,h in diag['fields'].items():assert digest(packet[key])==h
    EQ(packet['axis'],d.axis);EQ(packet['q'],d.q if t==FUTURE else annual.info.index)
    EQ(packet['ids'],np.where(z['ids']>=0,d.axis[z['ids'].clip(min=0)],-1))
    return NS(single=single,pair=rival,one=one,two=two,x=z['vectors'],targets=z['ids'],sealed=packet['duels'])
def twin(primary,rival,t):
    if not rival.settings['training_only']or primary.settings['policy']['transfer']!='real':return False
    return sorted(map(int,rival.settings['records']))==list(range(START,t))
def panel(b,state,matrix,q,t,baseline=False):
    offered=state.targets[q].copy()
    if not baseline:offered[:,-1]=t
    # Retain panel order among the fifteen existing choices. For the
    # queried target, use any existing local or Joint fields. Nonnominees
    # beyond the upstream powers get zeros plus the historical covariates.
    n=len(q)
    eligible=80 if state.one.joint else 64
    outer=b.ids[q,:eligible]
    eq=(offered[:,:,None]==outer[:,None,:])&(offered[:,:,None]>=0)
    which=eq.argmax(2);ok=eq.any(2)
    if baseline:assert np.all(ok==(offered>=0))
    else:assert np.all(ok[:,:-1]==(offered[:,:-1]>=0))
    design=NS(ids=np.full((n,80),-1,'i2'),features=np.zeros((n,64,64),'f2'),
         peers=np.zeros((n,80,48),'f2'),context=b.context)
    design.ids[:,:16]=offered
    r,j=np.nonzero(ok&(which<64))
    design.features[r,j]=b.features[q[r],which[r,j]]
    if state.one.joint:
        i,k=np.nonzero(ok)
        design.peers[i,k]=b.peers[q[i],which[i,k]]
    ix,fields=columns(design,matrix,state.one,slice(None))
    assert np.all(ix[:,0]==state.targets[q,0])
    if baseline:
        EQ(ix,state.targets[q]);EQ(fields.astype('f2'),state.x[q])
        return
    found=ix==t[:,None]
    assert np.all(found.sum(1)==1)
    return fields[found].astype('f2')
def gather(b,state,q,t,matrix):
    valid=state.targets[q]==t[:,None]
    located=valid.any(1);k=valid.argmax(1)
    requested=state.x[q,k].copy()
    missing=np.flatnonzero(~located)
    test=np.arange(min(1152,len(b.q)))
    panel(b,state,matrix,test,None,True)
    for start in range(0,len(missing),960):
        r=missing[start:start+960]
        requested[r]=panel(b,state,matrix,q[r],t[r])
    assert np.isfinite(requested).all()
    return requested,np.where(located,k,-1).astype('i2')
def unary(z,q,t,raw):
    xx=np.stack([z.x[q,0],raw],axis=1)
    result=[]
    for mode in ('direct','observed','conditional','versus'):
        m=z.single.boosters[mode]
        src=relative(xx)[:,1]if mode=='versus'else raw
        v=m.decision_function(src.astype('f8')).astype('f')
        if mode=='versus':v[t==z.targets[q,0]]=0.
        result.append(v)
    return np.column_stack(result)
def binary(z,raw,t,ab,prior,relation):
    count=len(ab);result=np.empty((count,3),'f8')
    for start in range(0,count,24576):
        part=ab[start:start+24576]
        x=raw[part];target=t[part];n=len(part)
        r=np.tile(np.arange(n),2)
        i=np.repeat(np.arange(2),n);j=1-i
        v=features(x,target,r,i,j,prior,relation,z.two).astype('f8')
        for col,key in enumerate(HEADS):
            positive,negative=np.split(z.pair.boosters[key].decision_function(v),2)
            result[start:start+n,col]=.5*(positive-negative)
    return result
def run():
    p=argparse.ArgumentParser()
    p.add_argument('primary',choices=['rkDuel'+c for c in 'ABCD'])
    p.add_argument('secondary',choices=['rkOppose'+c for c in 'ABCDEF'])
    p.add_argument('offer',choices=['measure','ind','joint'])
    a=p.parse_args()
    year=END if a.primary[-1]in 'CD'else FUTURE
    side=a.primary[-1]in 'BD'
    if a.offer!='measure':assert side==(a.offer=='joint')
    torch.set_num_threads(1)
    d=registered();source=readout('rkGraphA',d);assert source.digest==AGG
    b=unpack_annual(year,source,d)
    z=fit_handles(a.primary,a.secondary,b,d,side)
    q,t=contacts(d,b,a.offer)
    ab=links((q,t))
    log('contacts',a.primary,a.secondary,a.offer,len(q),len(ab))
    prior=molecule_pressure(d,year)
    with threadpool_limits(limits=1):
        matrix=graph(d,z.one)
        x,pos=gather(b,z,q,t,matrix)
    labels=np.flatnonzero(pos>=0)
    log('features',len(q),len(labels),x.shape)
    with threadpool_limits(limits=int(os.environ['THREADS']),user_api='openmp'):
        point=unary(z,q,t,x)
        votes=binary(z,x,t,ab,prior,matrix)
    assert np.isfinite(point).all()and np.isfinite(votes).all()
    # Re-evaluate each previously nominated pair to check exact agreement
    # with its sealed forecast at the originally stored half-precision.
    check=np.flatnonzero((pos[ab]>=0).all(1))
    slot=np.zeros((16,16),int)
    slot[UPPER]=np.arange(120)
    u,v=pos[ab[check]].T
    expected=z.sealed[q[ab[check,0]],slot[np.minimum(u,v),np.maximum(u,v)]]
    reproduced=(votes[check]*np.where(u<v,1.,-1.)[:,None]).astype('f2')
    EQ(reproduced,expected)
    if year==FUTURE:
        raw=data(z.single.base/'final.npz',z.single.proof['archive'],['scores'])['scores']
        old=raw[q[labels],pos[labels]]
        EQ(old[:,[3,2,0,1]],point[labels])
    arrays=dict(rows=q,target=t,positions=pos,point=point,ab=ab,votes=votes.astype('f'))
    base,_=folder(os.environ['UNIT']);base.mkdir(parents=True,exist_ok=True)
    final=base/'direct.npz';atomic(final,lambda stream:np.savez_compressed(stream,**arrays))
    codes=['prospect_blindpair22.py','prospect_duel22.py','prospect_oppose22.py','contest_late22.py']
    meta=dict(script={k:sha(Path(__file__).with_name(k))for k in codes},
           inputs={k:PINS[k]for k in (a.primary,a.secondary)},axis=digest(d.axis),
           graph=AGG,evaluation_signs_used=False,unary=['direct','observed','conditional','versus'],pair=list(HEADS),
           year=year,order=a.offer,joint=side,requests=len(t),represented=len(labels),overlap=len(check),
           pairs=len(ab),output=sha(final),bytes=final.stat().st_size,fields={k:digest(v)for k,v in arrays.items()},
           job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    doc=base/'proof.json';record(doc,meta)
    log('ready',sha(doc),final.stat().st_size)
if __name__=='__main__':run()
