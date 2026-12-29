"""Stateless aggregation of donor pharmacology after receptor withholding.

Input similarities are the existing mean over five fingerprints and a
concentrated alternative. This module has no dependency on assessment files.
"""
import numpy as np
N_DIRECT=20
PREFIX=48
DIRECT_FIELDS=('query_top','query_tail','query_sharp','query_separation','quantity',
    'spread','mass','sharp','diffuse','hit_weight','max_sim','max_sharp','max_active','max_weak',
    'activity','sharp_activity','diffuse_activity','potency','precision','endpoint','promiscuity','positive_count',
    'negative_count','top_margin','prior_score')
def table(data,bank,n):
 # Equal contribution per assayed compound-protein pair. A contradictory
 # historical sign is a fractional observation of both signs.
 x,t,y,end,px=[data[k]for k in ('x','target','raw','assay','px')]
 rec=np.flatnonzero(bank)
 use=bank[t];r=x[use];c=np.searchsorted(rec,t[use]);m=len(rec)
 key,ii,cnt=np.unique(r.astype('i8')*m+c,return_inverse=True,return_counts=True);ii=ii.ravel()
 row=key//m;col=key%m
 def mean(v):return (np.bincount(ii,weights=v[use])/cnt).astype('f')
 yes=mean(y);ep=mean(end)
 exact=mean(np.isfinite(px))
 strength=mean(np.where(np.isfinite(px),((px-6.)/2.).clip(-1.5,1.5),0.))
 p=np.r_[0,np.cumsum(np.bincount(row,minlength=n))]
 return dict(offset=p.astype('i4'),j=col.astype('i4'),active=yes,potency=strength,endpoint=ep,
    exact=exact,rec=rec.astype('i4'))
def evidence(model,index,avg,focus):
 assert index.shape==avg.shape==focus.shape and index.shape[1]==PREFIX
 n=len(index);m=len(model['rec']);p=model['offset']
 a=avg.astype('f');b=focus.astype('f')
 assert (np.diff(a,axis=1)<=0).all()and np.all(a>0)and np.all(b>=0)
 start=p[index.ravel()];size=p[index.ravel()+1]-start
 assert np.min(size)>=1
 edge=np.repeat(np.arange(len(size),dtype='i4'),size)
 item=edge//PREFIX;rank=edge%PREFIX
 pos=np.arange(len(edge))+np.repeat(start-np.r_[0,size.cumsum()[:-1]],size)
 key=item*m+model['j'][pos]
 unique,back=np.unique(key,return_inverse=True)
 back=back.ravel()
 q=unique//m;j=unique%m
 degree=size[edge].astype('f');prior=1/np.sqrt(degree)
 sign=model['active'][pos];sharp=b.ravel()[edge];v=a.ravel()[edge]
 at=lambda x:x[item]
 near=(np.exp((v-at(a[:,0]))*19.)*np.power(1.+rank,-.26)*prior).astype('f')
 spec=(np.exp((sharp-at(b.max(1)))*35.)*np.power(1.+rank,-.33)*prior).astype('f')
 neutral=(np.exp((v-at(a[:,0]))*5.)*np.power(1.+rank,-.12)*prior).astype('f')
 def total(z):return np.bincount(back,weights=z,minlength=len(unique)).astype('f')
 def peak(z):
  a=np.zeros(len(unique),'f');np.maximum.at(a,back,z);return a
 def share(z):return z/np.bincount(q,weights=z,minlength=n)[q].astype('f').clip(1.e-9)
 mass=total(near);hard=total(spec);lo=total(neutral)
 positive=total(near*sign)
 act=positive/mass.clip(1.e-9);sa=total(spec*sign)/hard.clip(1.e-9)
 prob=total(neutral*sign)/lo.clip(1.e-9)
 maximum=peak(v);maxsp=peak(sharp)
 r2=peak(v*(sign>0));rw=peak(v*(sign<1))
 # Direct nominees. Final scoring can change this order and include new proteins.
 score=(.52*share(mass)+.32*share(hard)+.16*share(lo))*(.42+.38*act+.2*sa)
 rank0=np.lexsort((j,-score,q));cnt=np.bincount(q,minlength=n)
 rank_per=np.arange(len(rank0))-np.repeat(np.r_[0,cnt.cumsum()[:-1]],cnt)
 good=rank_per<N_DIRECT;use=rank0[good]
 top=score[rank0[np.r_[0,cnt.cumsum()[:-1]]]]
 targets=np.full((n,N_DIRECT),-1,'i4');targets[q[use],rank_per[good]]=model['rec'][j[use]]
 vals=np.column_stack((a[q,0],a[q,-1],b.max(1)[q],a[q,0]-a[q,5],np.log1p(cnt[q]),
   np.log1p(total(np.ones(len(near)))),np.sqrt(share(mass)),np.sqrt(share(hard)),np.sqrt(share(lo)),np.log1p(mass),
   maximum,maxsp,r2,rw,act,sa,prob,total(near*model['potency'][pos])/mass.clip(1.e-8),
   total(near*model['exact'][pos])/mass.clip(1.e-8),total(near*model['endpoint'][pos])/mass.clip(1.e-8),
   total(near*np.log1p(degree))/mass.clip(1.e-8),np.log1p(total(sign)),np.log1p(total(1.-sign)),
   score-top[q],score))
 assert vals.shape[1]==len(DIRECT_FIELDS)
 features=np.zeros((n,N_DIRECT,len(DIRECT_FIELDS)),'f2');features[q[use],rank_per[good]]=vals[use]
 assert np.isfinite(features).all()and np.all(targets[:,0]>=0)
 return targets,features

