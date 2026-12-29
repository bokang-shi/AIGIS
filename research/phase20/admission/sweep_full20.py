"""Issue receiver curves, without consulting the development labels."""
import admit20 as c
import curve20 as cv
import numpy as np
import time,sys,os

HOME=c.STORE/'curve_A'
CACHE=c.CACHE/'curve_A'
SCRIPTS=cv.CONFIG+('sweep20.py','sweep_full20.py')
def reference(z,x,info,t):
    pop=lambda a:np.unpackbits(a,axis=-1).sum(-1).astype('f8')
    inter=pop(z&x[None]);union=pop(z|x[None])
    v=inter/np.maximum(1,union)
    sim=np.floor((2*v[:,0]+v[:,1]+v[:,2]+v[:,3]+v[:,4])*(65535./6)+.5)
    m=len(z)
    idx=np.repeat(np.arange(m),np.diff(info.ptr))
    order=np.sort(sim)
    rank=m-np.searchsorted(order,sim)
    out=np.zeros((len(cv.R),t,len(cv.D)),'f')
    for j in range(len(cv.R)):
        for i in range(t):
            mask=info.target==i
            if j==len(cv.R)-1:
                a=np.argsort(info.decoy)[idx[mask]]
            else:
                a=idx[mask&(info.code&(1<<j)!=0)]
            assert len(a)==info.support[j,i]
            w=a[np.argsort(rank[a])]
            p=rank[w]
            value=out[j,i]
            value[0]=np.log1p(len(p))
            value[1:4]=np.log(np.r_[p,m+1,m+1,m+1][:3].astype(float))
            value[4:7]=np.r_[sim[w],0,0,0][:3]/65535.
            k=np.arange(1,len(w)+1);e=len(w)*(p/float(m))
            roots=(np.maximum(k-e,0)**2/(k+e+1)).astype('f')
            h=np.argmax(roots) if len(w) else 0
            if len(w) and roots[h]>0:
                value[7]=np.sqrt(roots[h])
                value[8]=np.log1p(float(k[h]))
                value[9]=np.log(float(p[h]))
            else:value[9]=np.log(m+1)
            value[10]=np.log1p((p<=m//100).sum())
    return out
def check(sc):
    rng=np.random.default_rng(77323)
    m=237;t=17
    z=rng.integers(0,256,(m,5,256),dtype='u1')
    z[:7]=0;z[7:12]=z[19]
    panels=[np.sort(rng.choice(t,rng.integers(1,9),replace=False))for _ in range(m)]
    ptr=np.r_[0,np.cumsum(list(map(len,panels)))]
    x=dict(target=np.hstack(panels).astype('i2'),ptr=ptr.astype('i4'),
           eligible=np.arange(t),roles=rng.integers(1,128,ptr[-1],dtype='u1'))
    xyz=sc.bind(x,z,2)
    queries=z[[1,7,14,23]]
    out=sc.predict(queries,2)
    c.eq(out[[2,1,1]],sc.predict(queries[[2,1,1]],1))
    c.eq(sc.cnt,np.unpackbits(z,axis=-1).sum(-1))
    gold=np.stack([reference(z,q,xyz,t)for q in queries])
    err=np.max(abs(out-gold))
    np.testing.assert_allclose(out,gold,atol=1.e-6,rtol=1.e-6)
    c.log('ORDER CENSUS FIXTURE',out.shape,err,c.sig(out))
    return dict(agreement=float(err),elements=gold.size,digest=c.sig(out))
def order(z):
    # Fixed, uncalibrated top lists. Lower-index tie breaking is deliberate.
    def take(j):
        v=z[:,j]
        s=v[:,:,7]+3.*v[:,:,4]+v[:,:,5]-.15*v[:,:,1]-.1*v[:,:,0]
        return s
    one=take(0);p=take(2)-.2*take(3);a=take(9)-.2*take(10)
    local=z[:,2,:,4]+.35*z[:,2,:,5]-.05*z[:,2,:,1]
    return np.stack([np.argsort(-value,axis=1,kind='stable')[:,:96]for value in (one,p,a,local,take(11))],2).astype('i2')
def sweep(pilot):
    sc=cv.Scanner()
    fixture=check(sc)
    if pilot=='test':return
    d=cv.inputs();m=len(d['address'])
    g=c.archive();x,_,q=c.roster(g)
    for p,z in [('q',q),('fold',x['fold'][q]),('eligible',x['eligible'])]:c.eq(d[p],z)
    del x,_
    info=sc.bind(d,cv.bank(d['address']),c.THREADS)
    c.log('CONTRACT',info.stats,sc.toolchain)
    assert info.stats['support']=='a586673c202fd6d056d2d2582d8568688e4b65bfc1a8ab9dd2ae715edafb6f73'
    assert info.stats['assignment']=='70eea63ff4c371750318b812a784b6ae05cdbf19ed8686720153a69be9758230'
    assert info.stats['swapped_profiles']==953311
    small=pilot=='pilot'
    v=np.arange(0,len(q),max(1,len(q)//144))[:144]if small else np.arange(len(q))
    t=time.perf_counter();bank=[];blocks=[]
    dest=CACHE/'cache.npy'
    if not small:
        CACHE.mkdir(exist_ok=True,parents=True)
        if dest.exists():raise FileExistsError(dest)
        temp=CACHE/('cache_'+os.environ['PBS_JOBID']+'.npy')
        cache=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=(len(v),c.S,len(cv.R),len(cv.D)))
    chunk=4*c.THREADS
    for start in range(0,len(v),chunk):
        sl=slice(start,start+chunk);ids=v[sl];fp=d['fp'][ids]
        z=sc.predict(fp,c.THREADS)
        top=order(z)
        if not start:
            test=[3,2,4,3,0]
            trial=sc.predict(fp[test],1)
            c.eq(z[test],trial)
            c.eq(order(trial),top[test])
            c.log('CENSUS RELOAD',ids[:5],c.sig(z[:5]))
            if not small:
                # Earlier pilot samples must reconstruct bit-for-bit.
                probe=np.arange(0,len(q),max(1,len(q)//144))[:144]
                assert c.sig(sc.predict(d['fp'][probe[:5]],2))=='a1ee53e930cd9dd17b2d650786c957089d316344c2aef10708c32ef9fae69682'
        bank.append(top)
        if not small:
            cache[sl]=z.transpose(0,2,1,3)
            blocks.append(c.sig(cache[sl]))
        nt=start+len(ids)
        if start%(4*chunk)==0 or nt==len(v):
            c.log('CENSUS',nt,'rows',round((time.perf_counter()-t)/nt*len(q),2),'seconds projected')
        del z,top
    forecast=np.concatenate(bank)
    c.log('NOMINATIONS',forecast.shape,c.sig(forecast))
    if small:return
    assert c.sig(forecast[probe])=='8738ebb60283845bbee914a6047ad1e5ea150f7dbeeb6dc9d5c8a2fc70b0cd99'
    cache.flush();del cache
    temp.replace(dest)
    h=c.sha(dest)
    z=np.load(dest,mmap_mode='r')
    assert all(blocks[j]==c.sig(z[i:i+chunk])for j,i in enumerate(range(0,len(v),chunk)))
    packet=c.store(HOME/'ranks.npz',dict(q=q,eligible=d['eligible'],fold=d['fold'],rank=forecast,
              support=info.support,roles=cv.R,fields=cv.D))
    receipt=c.save(HOME/'ranks.json',dict(script=c.code(SCRIPTS),scores=packet,
       archive=c.PROFILES,raw=cv.SIGNED,register=info.stats,roster=c.sig(q),
       code=sc.toolchain,labels_opened=False,cache=h,fixture=fixture))
    c.log('HISTORICAL CURVES',receipt,packet,h)
if __name__=='__main__':
    assert sys.argv[1]in ('pilot','test','all')
    sweep(sys.argv[1])
