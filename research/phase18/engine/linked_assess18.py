"""Development outcomes are joined only after forecast assets are sealed."""
from linked_fit18 import *
from linked_policy18 import *
import scipy.sparse as sp
from metric_light18 import performance
RANK_PINS=load(HERE/'linked_scores18.json')
def anchor(name,*keys):
 path=(I if name=='evaluation/offaxis_identity.npz' else PRIVATE)/name
 assert sha(path)==RANK_PINS[name]
 return read(path,*keys)
def anchors(k):
 bank=anchor('evaluation/alignment/common/screen/'+k+'/orders.npz','origin','sure','minimal_first')
 v=anchor('publication/results/offer_orders/'+k+'/full_specific_rescue_2_paired.npz','origin','refine')
 assert np.array_equal(v['origin'],bank['origin'])
 bank['refine']=v['refine']
 return bank
def components(n,paper):
 a,b=paper.T;b=np.unique(b,return_inverse=True)[1].ravel()+n
 v=int(b.max())+1
 mat=sp.csr_matrix((np.ones(len(a),'i4'),(a,b)),shape=(v,v))
 return sp.csgraph.connected_components(mat,directed=False)[1][:n]
def labels(k,origin):
 if k in DAYS:
  d=get_labels(k);n=len(origin)
  assert np.array_equal(origin,d['origin'])
  d['block']=components(n,d['papers']);d['scaffold']=np.arange(n)
  keep=d['y']>=0
 else:
  f=I/'evaluation'/(k+'.npz');assert sha(f)==LATE[k]
  d=read(f,'q','t','y','report_pair','report_doc','scaffold_group')
  n=len(d['scaffold_group']);d['scaffold']=d['scaffold_group']
  keep=np.isin(d['q'],origin)
  if k=='offaxis':
   masks=anchor('evaluation/offaxis_identity.npz','identity_pair_keep','identity_report_keep')
   keep &= masks['identity_pair_keep']
  subset=keep[d['report_pair']]
  if k=='offaxis':subset &= masks['identity_report_keep']
  pairs=np.column_stack([d['q'][d['report_pair'][subset]],d['report_doc'][subset]])
  d['block']=components(n,pairs)
  assert len(np.unique(d['q'][keep]))==(2651 if k=='offaxis'else 45100)
 assert np.isin(d['y'][keep],[0,1]).all()
 if k in DAYS:
  # Episodes store global molecule rows, labels and publications store
  # within-window positions. Only late forecasts need an origin subset.
  idx=np.arange(n,dtype='i4');origin=idx
 else:
  idx=np.full(n,-1,'i4');idx[origin]=np.arange(len(origin))
 d.update(q=idx[d['q'][keep]],t=d['t'][keep],y=d['y'][keep],block=d['block'][origin],scaffold=d['scaffold'][origin])
 assert d['q'].min()>=0 and d['q'].max()<len(origin)
 return d
def auc(x,y):
 from scipy.stats import rankdata
 if len(y)==0 or y.max()==y.min():return np.nan
 pos=y==1;n=int(pos.sum())
 return (rankdata(x)[pos].sum()-n*(n+1)/2)/(n*(len(y)-n))
def macro(x,y,ids):
 splits=np.argsort(ids,kind='stable');u,c=np.unique(ids,return_counts=True)
 a=np.add.reduceat(y[splits].astype(int),np.cumsum(c)-c)
 vals=[];both=np.flatnonzero((a>0)&(a<c))
 ends=np.cumsum(c)
 for i in both:
  t=splits[ends[i]-c[i]:ends[i]]
  vals.append(auc(x[t],y[t]))
 return len(vals),float(np.mean(vals))if vals else np.nan
def measured(k,mode,z,d):
 q=d['q'];ix,j=np.where((z['ids'][q]==d['t'][:,None])&z['unique'][q])
 assert len(np.unique(ix))==len(ix)
 sel=q[ix];lab=d['y'][ix]
 for subset,present in [('all',np.ones(len(ix),bool)),('fixed64',j<64)]:
  y=d['y'];signed=z['scores'][sel[present],j[present]]
  row=dict(panel=k,model=mode,slate=subset,width=z['ids'].shape[1] if subset=='all'else 64,
    n=len(y),covered=int(present.sum()),actives=int((y==1).sum()),weak=int((y==0).sum()),
    distinct_receptors=int(np.unique(d['t'][ix[present]]).size),returned_active=int(lab[present].sum()),
    returned_weak=int((lab[present]==0).sum()))
  values=heads(signed[:,None,:]);t=d['t'][ix[present]]
  for name in ['observed','measured','retrieval','utility']:
   a=values[name].ravel()
   p1,v1=macro(a,lab[present],t);p2,v2=macro(a,lab[present],sel[present])
   yield dict(row,head=name,auc=auc(a,lab[present]),receivers=p1,within_target=v1,molecules=p2,within_molecule=v2)
def ci(groups,delta):
 u,b=np.unique(groups,return_inverse=True);b=b.ravel();n=len(u)
 if n<2:return n,np.nan,np.nan,np.nan
 sums=np.bincount(b,weights=delta);counts=np.bincount(b)
 rng=np.random.default_rng(562612)
 sampling=rng.integers(n,size=(2200,n))
 v=sums[sampling].sum(1)/counts[sampling].sum(1)
 low,high=np.quantile(v,[.025,.975])
 return n,low,high,((sums.sum()-sums)/(counts.sum()-counts)).min()
def assess(k,modes,tag,probe=False):
 risk=foundation(('2023_05' if k in LATE else k)+'/early','risk')['risk']
 if k in LATE:bank=anchors(k);origin=bank.pop('origin')
 else:bank={};origin=foundation(k+'/episodes','queries')['queries']
 d=labels(k,origin)
 keep=np.ones(len(d['q']),bool)
 if k in LATE:assert np.all(risk[d['t']]==(k=='offaxis'))
 rows=[];contr=[];sign=[];orders={};evidence={};pr=None
 def record(n,a):orders[n]=a.astype('i2')
 for name,v in bank.items():record(name,v)
 for m in modes:
  if not probe:
   b=verified('linked_fit_'+('back'if k in DAYS else'late')+'_'+m,False)
   assert b['program']==provenance_fit()
   f=forecast_path(m,k);assert b['files'][str(f.relative_to(R))]==sha(f)
   evidence[m]=sha(f);x=read(f)
   assert x['heads'].tolist()==HEADS
  else:
   x=inputs(k,'direct');x['scores']=x['x'][:,:,[3,4,5,6]].astype('f')*5.
  if k in LATE:
   assert np.array_equal(x['origin'],np.arange(len(x['origin'])))
   x={s:x[s][origin] for s in ('ids','unique','scores','origin')}
  assert np.array_equal(x['origin'],origin)
  h=heads(x['scores'])
  if m=='direct':pr=h['utility'];ids=x['ids'];assert not risk[ids].any()
  assert np.array_equal(x['ids'][:,:64],ids)
  sign.extend(measured(k,m,x,d))
  for key in ('retrieval','observed','factored','competition','utility','selective'):
   record(m+'_'+key,take(x['ids'],h[key],x['unique']))
  if k in LATE:
   for name,v in bank.items():
    for method,u in generate(v,x['ids'],h['utility'],pr,x['unique'],risk).items():
     record(name+'__'+m+'__'+method,u)
  del x,h;gc.collect()
  stamp('assess',k,m,len(orders))
 metrics={};aps={}
 for name,order in orders.items():
  r,ap,active=performance(d,keep,order)
  if k in LATE:
   assert active.sum()==(1930 if k=='offaxis'else 38046)
  rows.append(dict(panel=k,rule=name,**r))
  metrics[name]=r;aps[name]=ap
 for name,order in orders.items():
  if '__'in name:
   base,model,treatment=name.split('__')
   pairs=[base,base+'__direct__'+treatment]
  elif name in bank:continue
  else:pairs=['direct_utility','direct_'+name.split('_')[-1]]
  for baseline in dict.fromkeys(pairs):
   if baseline==name:continue
   diff=aps[name]-aps[baseline]
   n,lo,hi,l1=ci(d['block'][active],diff[active])
   a=metrics[name];b=metrics[baseline]
   contr.append(dict(panel=k,rule=name,baseline=baseline,delta_map=diff[active].mean(),blocks=n,lo=lo,hi=hi,omit_one_min=l1,
     delta_hit1=a['hit1']-b['hit1'],delta_recall=a['recall10']-b['recall10'],delta_active=a['active_hits']-b['active_hits'],
     delta_weak=a['weak_hits']-b['weak_hits'],different=int((order!=orders[baseline]).any(1).sum())))
 if probe:
  print(k,[(name,r['map10'],r['active_hits'])for name,r in metrics.items()if name in bank or name=='direct_utility']);return
 root=F/'linked'/tag/k;files=[]
 for data,stem in ((rows,'metrics'),(sign,'measurement'),(contr,'contrasts')):
  f=root/(stem+'.tsv');table(f,data);files.append(f)
 f=O/'linked'/tag/(k+'_orders.npz');save(f,origin=origin,**orders);files.append(f)
 done('linked_report_'+tag+'_'+k,files,forecasts=evidence,controls=RANK_PINS,modes=modes)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--pilot',action='store_true');p.add_argument('--tier',choices=['primary','expanded','core'],default='expanded')
 args=p.parse_args();key=[DAYS[-1],*LATE][SLOT-1]
 ways={'core':['direct'],'primary':['direct','primary'],'expanded':[k for k in MODES if k!='primary']}
 assess(key,['direct']if args.pilot else ways[args.tier],args.tier,args.pilot)
