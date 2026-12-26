"""Historical exposure controls for original-catalogue assignment.

Every exposed identity counts once per receptor, even after repeat assays,
endpoints or papers. Explicitly contradictory signs and endpoint conflicts
establish exposure only. An alternative is a confirmed historical identity
that was assigned to another receptor. Missing measurements are never used
as weak labels. Matching is performed wholly inside the C/P23 gallery.
"""
from bench import *
from series_paths18 import compressed,digest
import assignment_neighbors18 as a
from assignment_neighbors18 import p,MODEL,CACHE,DIR
import gc
SEED=9207143
PARTS=8
PACKAGE=MODEL/'cases.npz';NOTE=REPORT/'assignment_cases.json'
def exposure(data,gallery):
 x=data['identity'];j=data['target'];y=data['sign']
 i=np.searchsorted(gallery,x)
 np.testing.assert_array_equal(gallery[i],x)
 assert np.isin(y,(-1,0,1)).all()
 k=len(gallery)
 key,index=np.unique(j.astype('i8')*k+i,return_inverse=True);index=index.ravel()
 target,case=np.divmod(key,k)
 hit=np.bincount(index,weights=y==1)>0
 low=np.bincount(index,weights=y==0)>0
 conflict=(np.bincount(index,weights=y<0)>0)|(hit&low)
 assert (hit|low|conflict).all()
 sign=np.where(conflict,-1,hit).astype('i1')
 degree=np.bincount(case,minlength=k);assert degree.min()>0
 src=(data['doc']>=19053)
 source=np.where(np.bincount(i,weights=src,minlength=k)>0,2,0)
 source+=np.bincount(i,weights=~src,minlength=k)>0
 assert source.min()>=1 and source.max()<=3
 # Each identity receives the average inverse square-root paper size.
 # Paper size is counted over unique identity--target exposures within a
 # document, so repeated assay endpoints cannot inflate its weight.
 nd=30000
 episode=np.unique(data['doc'].astype('i8')+nd*index)
 row,doc=np.divmod(episode,nd)
 period=target[row]*nd+doc
 _,rev,frequency=np.unique(period,return_counts=True,return_inverse=True);rev=rev.ravel()
 weights=np.bincount(row,weights=1./np.sqrt(frequency[rev]))/np.bincount(row)
 assert np.all((weights>0)&(weights<=1.))
 count=np.bincount(target,minlength=TGT).astype('i4')
 out=dict(case=case.astype('i4'),degree=degree.astype('i4'),source=source.astype('i1'),sign=sign,count=count,
    target=target.astype('i2'),eligible=data['eligible'],paper_weight=weights.astype('f'),gallery=gallery)
 return out
def strata(data,x,d):
 # Preserve source mix, report-degree class, repeat-document status,
 # scaffold availability and six bins of fingerprint size. Exact classes
 # are held fixed in the hard versus exchangeable-background comparison.
 gallery=x['gallery'];n=x['degree'];src=x['source']
 repeat=data['multiplicity'][gallery]>1
 available=data['scaffold'][gallery]>=0
 bits=a.search.totals(d).sum(1)
 width=np.searchsorted(np.array([200,350,500,675,900]),bits,side='left')
 degree=np.minimum(n,4)-1
 codes=(((((src.astype('i4')-1)*4+degree)*2+repeat)*2+available)*6+width).astype('i2')
 members=np.argsort(codes,kind='stable').astype('i4')
 size=np.bincount(codes,minlength=3*4*2*2*6).astype('i4');starts=size.cumsum()-size
 return codes,members,starts,size
def select(case,near,strata0,rng):
 codes,members,starts,size=strata0
 n=len(case);foreground=np.zeros(len(codes),bool);foreground[case]=True
 # Interleave ranks across the two searches, eliminating donors reporting
 # this receptor before truncation. Stable row shuffling prevents first-ID
 # selection when a rank boundary cuts through a large set of ties.
 order=rng.permutation(n);x=near[case[order]].transpose(2,1,0).ravel()
 keep=np.flatnonzero(~foreground[x])
 _,ix=np.unique(x[keep],return_index=True)
 chosen=keep[np.sort(ix)[:min(75000,max(80,n*4))]]
 hard=x[chosen];origin=case[order[chosen%n]]
 distance=chosen//(2*n)+1;mode=(chosen//n)%2
 strata=codes[hard];sort=np.argsort(strata,kind='stable')
 bins,begin,counts=np.unique(strata[sort],return_index=True,return_counts=True)
 control=np.empty_like(hard)
 for group,start,amount in zip(bins,begin,counts,strict=True):
  # Uniform without replacement within each stratum excluding foreground.
  # Overlap with the selected backgrounds is allowed, never with reporters.
  # Sparse strata fall back to exact enumeration, not relaxed matching.
  y=members[starts[group]:starts[group]+size[group]]
  if amount*30>=len(y)or len(y)<256:
   pool=y[~foreground[y]]
   sample=rng.choice(pool,size=amount,replace=False)
  else:
   count=min(len(y),max(16,2*int(amount)))
   pool=y[rng.choice(len(y),size=count,replace=False)]
   pool=pool[~foreground[pool]]
   sample=pool[:amount]if len(pool)>=amount else rng.choice(y[~foreground[y]],size=amount,replace=False)
  control[sort[start:start+amount]]=sample
 assert np.array_equal(codes[hard],codes[control])
 assert not foreground[hard].any()and not foreground[control].any()
 assert np.unique(hard).size==len(hard)==np.unique(control).size
 assert foreground[origin].all()
 return dict(hard=hard.astype('i4'),random=control.astype('i4'),origin=origin.astype('i4'),rank=distance.astype('u1'),view=mode.astype('u1'))
def partition(count,degree):
 # Work is roughly proportional to the number of training rows and the
 # number of independently fitted estimators for non-trivial receptors.
 weight=count+degree+900*(count>=12)+100*(count>0)
 slots=np.full(TGT,-1,'i2');tot=np.zeros(PARTS,'i8')
 for t in np.argsort(-weight,kind='stable'):
  if not count[t]:continue
  slot=int(tot.argmin());tot[slot]+=weight[t];slots[t]=slot
 return slots,tot
def design(data,gallery,d,near):
 x=exposure(data,gallery);k=len(gallery);target=x['target']
 bins=strata(data,x,d);x['stratum']=bins[0]
 assert (x['count'][~x['eligible']]==0).all()
 assert near.min()>=0 and near.max()<k
 rows=[];meta=[]
 starts=x['count'].cumsum()-x['count']
 degree=np.zeros(TGT,'i4')
 for t in np.flatnonzero(x['count']):
  j=slice(int(starts[t]),int(starts[t]+x['count'][t]))
  assert (target[j]==t).all()
  case=x['case'][j];sign=x['sign'][j]
  sample=select(case,near,bins,np.random.default_rng(SEED+int(t)))
  n=len(sample['hard']);degree[t]=n;rows.append(sample)
  overlap=np.intersect1d(sample['hard'],sample['random']).size
  meta.append(dict(target=t,reports=len(case),active=(sign==1).sum(),weak=(sign==0).sum(),
      conflict=(sign<0).sum(),alternatives=n,shared=int(overlap),median_rank=float(np.median(sample['rank']))if n else None,
      reporting_neighbors=int(np.unique(sample['origin']).size),multi_paper=(data['multiplicity'][gallery[case]]>1).sum()))
 for key in rows[0]:x[key]=np.concatenate([r[key]for r in rows])
 x['degree_controls']=degree
 x['slots'],load=partition(x['count'],degree)
 return x,meta,load
def validate_case(x):
 assert x['gallery'].size==447419 and (x['count']>0).sum()==1931
 assert x['eligible'].sum()==2117 and (x['count'][~x['eligible']]==0).all()
 assert len(x['case'])==702597 and np.bincount(x['sign']+1).tolist()==[5841,241088,455668]
 assert np.diff(x['target'].astype('i8')*len(x['gallery'])+x['case']).min()>0
 assert np.array_equal(x['slots']>=0,x['count']>0)
 assert len(x['hard'])==len(x['random'])==x['degree_controls'].sum()
 assert np.array_equal(x['stratum'][x['hard']],x['stratum'][x['random']])
 assert x['rank'].min()>=1 and x['rank'].max()<=a.DEPTH
 np.testing.assert_array_equal(np.bincount(x['target'],minlength=TGT),x['count'])
 return x
def run():
 assert ON_CX3
 started=time.time()
 data,gallery,d,roster=a.roster()
 ids,sim,pins=a.recover(gallery);del sim
 # Convert the original group keys to compact gallery addresses exactly.
 lookup=np.full(p.N_ID,-1,'i4');lookup[gallery]=np.arange(len(gallery))
 near=lookup[ids];assert near.min()>=0
 del ids;gc.collect()
 x,meta,load=design(data,gallery,d,near);validate_case(x)
 cfg=dict(source=sha(Path(__file__)),search=sha(HERE/'assignment_neighbors18.py'),role=p.ROLE,labels=0,
   roster=roster,inputs=pins,gallery=digest(gallery),chemistry=digest(d),seed=SEED,tasks=PARTS)
 out=compressed(PACKAGE,**x)
 tab=table('assignment_cases_by_target',meta)
 stats=dict(reports=len(x['case']),targets=len(meta),identity=len(gallery),active=int((x['sign']==1).sum()),
   weak=int((x['sign']==0).sum()),conflict=int((x['sign']<0).sum()),alternatives=len(x['hard']),
   no_background=int(sum(v['alternatives']==0 for v in meta)),matched_attributes=5,
   random_overlap=float(sum(v['shared']for v in meta)/len(x['hard'])),rank=np.quantile(x['rank'],[.1,.5,.9]).tolist(),
   changed_positions=int((x['hard']!=x['random']).sum()),slots=load.tolist())
 done(NOTE.stem,[out,tab],configuration=cfg,signature=a.signature(cfg),summary=stats,seconds=time.time()-started)
 log('assignment training controls verified',stats)
def verified():
 rec=json.loads(NOTE.read_text());cfg=rec['configuration']
 assert rec['signature']==a.signature(cfg)and cfg['source']==sha(Path(__file__))
 assert cfg['search']==sha(HERE/'assignment_neighbors18.py')and cfg['roster']==sha(p.NOTE)
 assert cfg['role']==p.ROLE and cfg['labels']==0 and cfg['tasks']==PARTS
 assert [sha(a.receipt(i))for i in range(a.PARTS)]==cfg['inputs']
 assert sha(PACKAGE)==rec['files'][PACKAGE.name]
 x=validate_case(read(PACKAGE));assert cfg['gallery']==digest(x['gallery'])
 return x,cfg
if __name__=='__main__':run()
