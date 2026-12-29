"""Freeze the original prior, transport history, then compare all positions."""
import gc,os,sys
import numpy as np
import cycle_projection20 as model
from cycle_projection20 import c,ARMS,REGIMES,retained,source,HOME,WEIGHTS,CACHE,fit,frame
from tensor_estimate20 import decision,top
FILES=model.FILES+('cycle_issue20.py',)
BATCH=320

def original(packet):
    h=packet.prior
    path=c.pin(retained.HOME/(packet.b.tag+'.npz'),h['evidence']['order'])
    data=c.read(path,'q','held','eligible','donor','test','full','restricted','direct')
    for name,v in data.items():
        if c.sig(v)!=h['evidence']['fields'][name]:raise ArithmeticError('parent coverage')
    return data
def place(x,prior,ids,slopes,axis):
    # At fixed report and earlier likelihood under the prior, change only held
    # heights. For an unpartitioned catalogue the user supplies the whole axis.
    basis=decision(prior,x)
    slope,alpha=model.scoring(x,prior,ids,slopes)
    fixed=basis[:,:,0].astype('f')
    logits=(np.log(alpha)+basis[:,:,2][:,ids][None,:,:]).astype('f')
    if not(np.isfinite(slope).all()and np.isfinite(logits).all()):raise ArithmeticError('nonfinite')
    full=np.empty((len(ARMS),len(x),10),'i2')
    short=np.empty_like(full)
    for j in range(len(ARMS)):
        fixed[:,ids]=logits[j]
        full[j]=axis[top(fixed)]
        short[j]=axis[ids[top(logits[j])]]
    c.eq(axis[top(basis[:,:,0].astype('f'))],full[ARMS.index('prior')])
    return full,short,logits,slope.astype('f')
def issue(tag,digest):
    if tag not in REGIMES:raise ValueError(tag)
    receipt=HOME/(tag+'.json')
    if receipt.exists():raise FileExistsError(receipt)
    weights=model.authenticate(tag,digest)
    context=source.setup()
    packet=fit.record(context,tag)
    archive=original(packet)
    ids=model.targets(packet);q=context.s['q'];axis=context.s['target']
    c.eq(packet.b.donors,archive['donor']);c.eq(q,archive['q']);c.eq(axis,archive['eligible'])
    if tag!='all':c.eq(ids,archive['held'])
    if len(ids)<10 or np.any(np.diff(ids)<=0):raise ValueError('receiver axis')
    inputs=source.molecules(context);e=source.Engine(c.THREADS)
    prior=retained.restored(packet.params,'prior')
    with c.threadpool_limits(c.THREADS,user_api='blas'):
        slopes,perm=model.coefficients(context,packet,weights)
    moved=int(np.sum(perm!=np.arange(len(perm))))
    c.log('CYCLE TRANSFER',tag,len(ids),len(perm),moved)
    n=len(q)
    p=WEIGHTS/(tag+'_transfer.npz')
    pkey=c.store(p,dict(ids=ids,coefs=slopes,exchange=perm),False)
    check=c.read(c.pin(p,pkey));c.eq(slopes,check['coefs']);c.eq(ids,check['ids'])
    full=np.empty((len(ARMS),n,10),'i2');short=np.empty_like(full)
    CACHE.mkdir(exist_ok=True,parents=True)
    tables={}
    for name in ('forecast','slope'):
        dest=CACHE/(tag+'_'+name+'.npy')
        if dest.exists():raise FileExistsError(dest)
        tables[name]=np.lib.format.open_memmap(dest,mode='w+',dtype='f4',shape=(len(ARMS),n,len(ids)))
    for i in range(0,n,BATCH):
        sl=slice(i,min(i+BATCH,n))
        z=retained.project(e,inputs.fresh[sl],packet.params)
        a,b,s,m=place(z,prior,ids,slopes,axis)
        full[:,sl]=a;short[:,sl]=b
        tables['forecast'][:,sl]=s;tables['slope'][:,sl]=m
    sanity=0.
    for ix in ([8],[17,51,n-1,51,1]):
        x=retained.project(e,inputs.fresh[ix],packet.params)
        a,b,s,m=place(x,prior,check['ids'],check['coefs'],axis)
        c.eq(a,full[:,ix]);c.eq(b,short[:,ix])
        for k,v in [('forecast',s),('slope',m)]:
            sanity=max(sanity,float(abs(tables[k][:,ix]-v).max()))
    if sanity>2.e-6:raise ArithmeticError('singleton output')
    # All nonintervened probabilities must reproduce every old prior rank.
    j=ARMS.index('prior');idx=retained.ARMS.index('prior')
    delta=int(np.sum(full[j]!=archive['full'][idx]))
    direct=int(np.sum(short[j]!=archive['restricted'][idx]))
    jc=ARMS.index('coupled');idxc=retained.ARMS.index('biological')
    cross=int(np.sum(short[jc]!=archive['restricted'][idxc]))
    if tag=='all':cross+=int(np.sum(full[jc]!=archive['full'][idxc]))
    c.log('CYCLE ARCHIVE',tag,delta,direct,cross,sanity)
    if delta or direct or cross:raise ArithmeticError('prior or coupled drift')
    scratch={}
    for key in list(tables):
        x=tables.pop(key);x.flush();del x
        scratch[key]=c.sha(CACHE/(tag+'_'+key+'.npy'))
    columns=dict(q=q,held=ids,eligible=axis,donor=packet.b.donors,direct=archive['direct'],
                 full=full,restricted=short,test=archive['test'],alpha=prior.alpha[ids])
    codes={name:c.sig(v)for name,v in columns.items()}
    data=c.store(HOME/(tag+'.npz'),columns,False)
    stamp=c.save(receipt,dict(role=tag,files=c.code(FILES),weights=digest,prior=frame.PIN[REGIMES.index(tag)],
           schema=ARMS,head=pkey,exchange=moved,total=len(perm),drift=[delta,direct,cross,sanity],
           data=data,fields=codes,scratch=scratch,outcomes=False))
    c.log('PROJECTION ISSUED',tag,stamp)
if __name__=='__main__':
    slot=int(os.environ['SLOT'])-1
    if slot not in range(len(REGIMES))or len(sys.argv)!=len(REGIMES)+1:raise ValueError('slot')
    with c.threadpool_limits(1,user_api='blas'):issue(REGIMES[slot],sys.argv[slot+1])
