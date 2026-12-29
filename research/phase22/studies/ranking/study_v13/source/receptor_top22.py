"""Nominate without a global ligand-neighbour truncation.

For each query score all 2,117 receptors against their own earlier active
and weak donors. Select a fixed 32-receptor panel by broad similarity,
local prominence over the background, and activity preference. Historical
outcomes never enter this module. Intermediate all-receptor screens are
released after each batch.
"""
from receptor_scan22 import *
WIDTH=32
def code():
    return {**sources(),'receptor_top22.py':sha(Path(__file__)),
            'prospect_material22.py':sha(Path(__file__).with_name('prospect_material22.py'))}
def highest(x,k):
    return np.argsort(-x,axis=1,kind='stable')[:,:k]
def features(x):
    # For each receptor the first ordering compares the best donor of
    # either sign. The second favours a specific local neighbourhood.
    a=x[:,:,0];b=x[:,:,1]
    u=a[:,:,:5].max(2)
    weak=b[:,:,:5].max(2)
    inv=a[:,:,10:15].mean(2)
    s=.54*a[:,:,20]+.16*u+.10*a[:,:,21]+.10*a[:,:,22]+.10*inv
    w=.54*b[:,:,20]+.16*weak+.10*b[:,:,21]+.10*b[:,:,22]+.10*b[:,:,10:15].mean(2)
    tested=np.maximum(s,w)
    # A heavily studied receptor has more chances to win by accident.
    size=a[:,:,25]
    neighbourhood=.45*a[:,:,24]+.25*a[:,:,23]+.30*a[:,:,21]
    contrast=s+.13*neighbourhood-.20*w-.013*size
    evidence=.60*s+.40*tested+.06*np.maximum(a[:,:,34],b[:,:,34])
    dense=.6*np.maximum(a[:,:,24],b[:,:,24])+.4*tested-.016*np.maximum(size,b[:,:,25])
    niche=.6*inv+.4*a[:,:,15:20].mean(2)-.011*size
    scores=[evidence,contrast,dense,niche]
    used=np.zeros_like(s,dtype=bool)
    selected=[];rows=np.arange(len(x))[:,None]
    for score,width in zip(scores,[16,7,5,4]):
        current=highest(np.where(used,-100.,score),width)
        assert not used[rows,current].any()
        selected.append(current);used[rows,current]=True
    ids=np.column_stack(selected)
    out={}
    for name,values in zip(('tested','contrast','density','niche','positive','weak'),[*scores,s,w]):
        pressure=values[rows,ids]
        first=values.max(1,keepdims=True)
        hi=pressure[:,0,None]
        level=values.mean(1,keepdims=True)
        spread=values.std(1,keepdims=True)
        out[name]=pressure
        out[name+'_gap']=pressure-first
        out[name+'_first']=pressure-hi
        out[name+'_unusual']=(pressure-level)/(spread+.03)
        out[name+'_mass']=np.broadcast_to(level,pressure.shape)
        out[name+'_spread']=np.broadcast_to(spread,pressure.shape)
    return ids,x[rows,ids],np.stack(list(out.values()),2),list(out)
def prepare_year(engine,d,year,batch,home,temp):
    card=home/f'{year}.json';target=temp/f'{year}.npz'
    f=frame(d,year)
    h=historical(d,f);reference=census(d,f)
    schema=dict(backend=engine.proof,design=code(),history=h.proof,clock=reference.info,controls=d.pin)
    if card.exists():
        old=json.loads(card.read_bytes())
        assert old['schema']==schema and old['packet']==sha(target)
        return sha(card)
    n=len(f.index);ix=np.arange(S,dtype='i4')
    panel=np.full((n,WIDTH),-1,'i2')
    detail=np.zeros((n,WIDTH,2,46),'f2');context=None
    total=0;count=0;start=time.time()
    for left in range(0,n,batch):
        sl=slice(left,min(n,left+batch));q=f.index[sl]
        r=NS(idx=np.repeat(q,S).astype('i4'),t=np.tile(ix,len(q)))
        values=bridge(engine,h,r)
        if left==0:proof=inspect(engine,h,r,values,4102+year)
        b=values.reshape(len(q),S,2,46)
        ids,x,additional,order=features(b)
        panel[sl]=ids;detail[sl]=x.astype('f2')
        if context is None:
            fields=order
            context=np.empty((n,WIDTH,len(order)),'f2')
        assert fields==order
        context[sl]=additional.astype('f2')
        total+=len(q)*len(h.perm);count+=len(q)
        del b,values,x,additional
        if left%(batch*8)==0:log(year,'progress',count,n,'pairs',total,'time',round(time.time()-start,2))
    assert count==n and (panel>=0).all()and(panel<S).all()
    assert np.all(np.diff(np.sort(panel,axis=1),axis=1)>0)
    raw=dict(ids=panel,measurements=detail,quantities=context,prior=reference.prior,index=f.index,axis=d.axis)
    assert all(np.isfinite(v).all()for v in raw.values())
    atomic(target,lambda stream:np.savez(stream,**raw))
    summary=dict(schema=schema,panel=WIDTH,rows=n,checked=proof,relations=total,clock=year,
          names=fields,size=target.stat().st_size,elapsed=time.time()-start,
          packet=sha(target),digests={k:digest(v)for k,v in raw.items()})
    record(card,summary)
    log('finished',year,n,total,round(summary['elapsed'],2),sha(card))
    return sha(card)
def run():
    p=argparse.ArgumentParser();p.add_argument('years',nargs='+',type=int);p.add_argument('--batch',type=int,default=768)
    a=p.parse_args();assert min(a.years)>=START and max(a.years)<=FUTURE
    home,temp=folder(os.environ['UNIT'])
    for f in (home,temp):f.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    d=registered()
    engine=prepare(d,temp,int(os.environ['THREADS']))
    books={}
    for year in a.years:books[str(year)]=prepare_year(engine,d,year,a.batch,home,temp)
    note=home/'frames.json'
    record(note,dict(schema=code(),yearly=books,job=os.environ['PBS_JOBID'],release=os.environ['REL'],
                     nreg=d.n,arguments=vars(a),evaluation_labels=0))
    log('all',sha(note))
if __name__=='__main__':run()
