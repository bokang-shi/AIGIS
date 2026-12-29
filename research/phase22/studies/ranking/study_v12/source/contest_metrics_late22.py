"""Matched first-report experiments and decomposition by opportunity.

Candidate and order effects telescope exactly per molecule. Common orders
remove nonshared nominations from both arms before truncating at ten.
Preference measures use every active/weak pair within the specified candidate
set. Conditional pair metrics are confined to that observed opportunity.
"""
import numpy as np
from scipy.special import expit,log_expit,stdtrit
from types import SimpleNamespace as NS

def paired(x,y,g):
    x=np.asarray(x,'f8');y=np.asarray(y,'f8')
    if not len(x):return dict(n=0)
    assert x.shape==y.shape==g.shape and x.ndim==1 and np.isfinite(x+y).all()
    z=y-x
    labels,index,counts=np.unique(g,return_inverse=True,return_counts=True)
    v=np.bincount(index.ravel(),weights=z)
    top=np.argsort(-v,kind='stable')
    effect=float(np.mean(z));m=len(v)
    out=dict(n=len(x),groups=m,first=x.mean(),second=y.mean(),delta=effect,net=z.sum(),
         up=(z>1.e-9).sum(),down=(z< -1.e-9).sum(),gained=z.clip(min=0.).sum(),lost=(-z).clip(min=0.).sum(),
         positive=(v>1.e-9).sum(),negative=(v< -1.e-9).sum(),macro=(v/counts).mean())
    if m>1:
        width=stdtrit(m-1,.975)*np.sqrt(m/(m-1))*np.linalg.norm(v-counts*effect)/len(z)
        out.update(lo=effect-width,hi=effect+width)
        for n in (1,3):
            u=top[min(m-1,n):]
            out['remove'+str(n)]=v[u].sum()/counts[u].sum()
    return out

def initiative(ids,measured,panels,duels):
    n,width=ids.shape;rows=np.arange(n)
    assert width==16 and measured.shape==ids.shape and duels.shape==(n,120,3)
    assert not np.any(measured[ids<0])
    assert np.isfinite(duels).all()
    offers={name:score.astype('f8')for name,score in panels.items()}
    ok=ids>=0
    left,right=np.triu_indices(16,1)
    # Build calibrated ranking alternatives without measurement input.
    estimates={'signed':duels[:,:,0].astype('f'),'reported':duels[:,:,1].astype('f'),
               'active':duels[:,:,2].astype('f')}
    estimates['balanced']=.30*estimates['signed']+.20*estimates['reported']+.50*estimates['active']
    estimates['factored']=estimates['signed']+estimates['reported']
    estimate=np.where(ok,offers['likelihood'],-np.inf)
    p=np.exp(.5*(estimate-estimate.max(1,keepdims=True)))
    p/=p.sum(1,keepdims=True)
    count=ok.sum(1,keepdims=True).clip(min=1)
    for name,v in estimates.items():
        x=np.zeros((n,width,width),'f')
        x[:,left,right]=v;x[:,right,left]=-v
        value=expit(x)
        confidence=np.minimum((value*ok[:,None,:]).sum(2)/count,(value*p[:,None,:]).sum(2))
        cm=confidence.clip(.001,.999)
        offers[name+'_borda']=np.where(ok,np.log(cm)-np.log1p(-cm),-np.inf)
        if name in ('active','balanced'):
            # Pairwise logits define desired score differences. Their
            # least-squares projection on a complete finite graph is a
            # row mean after subtracting any irrelevant global constant.
            transitive=(x*ok[:,None,:]).sum(2)/count
            offers[name+'_projection']=np.where(ok,transitive,-np.inf)
        del x,value
    offers['hybrid']=.43*estimate+.30*offers['balanced_borda']+.27*offers['factored_borda']
    offers['challenge']=.50*offers['contest']+.50*offers['balanced_borda']
    return NS(ids=ids,measured=measured,score=offers,valid=ok,logits=estimates)

def align(a,b):
    same=(a.ids[:,:,None]==b.ids[:,None,:])&a.valid[:,:,None]&b.valid[:,None,:]
    assert same.sum(1).max()<=1 and same.sum(2).max()<=1
    assert np.all(same.any(2).sum(1)>0)
    return (same.any(2),same.any(1)),same.argmax(2)

def describe(x,s,v,n):
    idx=np.argsort(-np.where(v,x.score[s],-np.inf),axis=1,kind='stable')[:,:10]
    sel=np.take_along_axis(np.where(v,x.measured,0),idx,axis=1)
    active=sel>0;weak=sel<0
    return dict(map10=(active*active.cumsum(1)/np.arange(1,11)).sum(1)/n.clip(min=1),
           hit1=active[:,0],hit10=active.any(1),recall10=active.sum(1)/n.clip(min=1),
           a1=active[:,0],w1=weak[:,0],a10=active.sum(1),w10=weak.sum(1))

def preference(x,scope):
    aa=(x.measured>0)&scope;ww=(x.measured<0)&scope
    r,p=np.nonzero(aa)
    k,j=np.nonzero(ww[r]);r=r[k];i=p[k];n=len(aa)
    count=np.bincount(r,minlength=n)
    index=np.zeros((16,16),int)
    index[np.triu_indices(16,1)]=np.arange(120)
    pair=index[np.minimum(i,j),np.maximum(i,j)]
    ptr=np.where(i<j,1.,-1.)
    samples={}
    def vote(k,delta):
        assert np.isfinite(delta).all()
        ok=(delta>0)+.5*(delta==0)
        samples[k]=np.bincount(r,weights=ok,minlength=n)/count.clip(min=1)
    for key,v in x.score.items():vote(key,v[r,i]-v[r,j])
    for key,v in x.logits.items():vote('pair_'+key,ptr*v[r,pair])
    return count,samples

def summarize(a,b,t,weak,groups,parts,block):
    candidate,mapping=align(a,b)
    rows=np.arange(len(t))[:,None]
    assert np.all(a.measured[candidate[0]]==b.measured[rows,mapping][candidate[0]])
    assert set(a.score)==set(b.score)
    assert all(len(g)==len(t)for g in groups.values())
    primary=next(iter(groups))
    changes={}
    def add(section,order,metric,x,y,use,allclusters=False):
        key='/'.join([section,order,metric]);assert key not in changes
        table={}
        for split,on in parts.items():
            pick=on&use
            if split!='all'and not pick.any():continue
            u={}
            for label,g in groups.items():
                if label==primary or allclusters and split=='all':u[label]=paired(x[pick],y[pick],g[pick])
            table[split]=u
        changes[key]=table
    # All eligible requests contribute count denominators, including unmeasured requests.
    valid=np.ones_like(t,dtype=bool);pos=t>0
    assert valid.all()
    common_a=((a.measured>0)&candidate[0]).sum(1)
    assert np.array_equal(common_a,((b.measured>0)&candidate[1]).sum(1))
    get=lambda q:((q.measured>0).sum(1),(q.measured<0).sum(1),q.valid.sum(1))
    (aa,aw,an),(ba,bw,bn)=map(get,(a,b))
    for name,x,y in [('active16',aa,ba),('weak16',aw,bw),('slots',an,bn),('full10',an>=10,bn>=10),
         ('unique_active',aa-common_a,ba-common_a),('hit_any',aa>0,ba>0)]:
        add('nomination','position',name,x,y,pos if name=='hit_any'else valid)
    add('nomination','position','ceiling',aa.clip(max=10)/t.clip(min=1),ba.clip(max=10)/t.clip(min=1),pos,True)
    a0,x0=preference(a,candidate[0]);a1,x1=preference(b,candidate[1])
    assert np.array_equal(a0,a1)
    ac,xc=preference(a,a.valid);bc,yc=preference(b,b.valid)
    rawcounts={}
    for cycle,num in [('intersection',a0),('independent',ac),('joint',bc),('all',t*weak)]:
        rawcounts[cycle]=dict(queries=int((num>0).sum()),pairs=int(num.sum()))
    for order in x0:
        add('preference',order,'matched',x0[order],x1[order],a0>0,True)
        for mode,j,count in [('single',xc,ac),('joint',yc,bc)]:
            add('preference',order,mode,j['duel'],j[order],count>0)
    for key in a.score:
        first=describe(a,key,a.valid,t);second=describe(b,key,b.valid,t)
        left=describe(a,key,candidate[0],t)
        right=describe(b,key,candidate[1],t)
        for name in first:
            mask=pos if name in ('map10','hit1','hit10','recall10')else valid
            add('issue',key,name,first[name],second[name],mask,name=='map10')
            if name in ('map10','a1','w1','a10','w10'):
                seq=[first[name],left[name],right[name],second[name]]
                for j,label in enumerate(('remove_self','intersection','add_peer')):
                    add(label,key,name,seq[j],seq[j+1],mask,name=='map10')
    return dict(block=block,common=rawcounts,changes=changes)
