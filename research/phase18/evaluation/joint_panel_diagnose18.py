from joint_panel_record18 import *
def inputs0():
 mode='mixed';meta,base=ledger(True)
 ready=jsonread(L/f'decisions/{mode}.json');record=jsonread(L/f'report/{mode}/checks.json')
 assert record['orders']==sha(L/f'decisions/{mode}.json')
 index=np.arange(47751,dtype='i4')
 p=read(BASE/'remote/publication/results/broad_joint/peers.npz')
 j=p['methods'].tolist().index(mode)
 peers=p['ids'][:,j];sim=p['scores'][:,j]
 cert=ready['signature']['inputs']
 a=product(mode,L,'direct',index,peers,{})
 b=product(mode,L,'first_study',index,peers,{})
 assert a[1]==cert['direct']and b[1]==cert['first_study']
 file=D/'forecasts/mixed.npz'
 assert sha(file)==jsonread(file.with_suffix('.json'))['data'] and sha(file.with_suffix('.json'))==meta['screen']['predictions']['mixed']
 anchors=read(file,'sure_dual_agree','early_dual')
 assert sha(base/'independent.npz')==meta['files']['independent']
 known=read(base/'independent.npz','known')['known']
 args=anchors['sure_dual_agree'].astype('i4'),anchors['early_dual'].astype('i4'),known,a[0],b[0],peers,sim
 review=allocate(*args)
 for k,x in review.items():assert stamp(x.astype('i2'))==ready['hashes'][k],k
 return args,index,{**anchors,**review}
def review():
 args,index,orders=inputs0();sure,early,known,a,b,peers,sim=args
 meta,y=labels(True);d=pack_panel('offaxis','identity',meta,y,index)
 source={k:v for k,v in orders.items()if k in ('sure_dual_agree','early_dual','series','historical','frequency_only','series_isolated')}
 for k in ['original','combined','overlap','distinct','transport','counter','frequency_free','solo']:source[k]=b[k]
 print('source',*source)
 for t in d.active_targets:
  for sign in (1,0):
   ix=d.ix[(d.t==t)&(d.y==sign)]
   if not len(ix):continue
   r=np.array([int(np.any(v[ix]==t,axis=1).sum())for v in source.values()])
   if r.max()>0:print(d.acc[t],'A'if sign else'W',len(ix),*r)
 print('both')
 print(known[sure].sum()/len(sure),known[early].sum()/len(early))
 for panel in DEV:
  d=pack_panel(panel,'identity',meta,y,index)
  keys=[sure,early]
  print(panel)
  for k,z in [('headT',~known[early[:,0]]),('anyT',(~known[early]).any(1)),
               ('strongD',a['joint_gate'][:,3]>1.1),('moreD',a['joint_gate'][:,3]>.05),
               ('lowD',a['joint_gate'][:,3]<-.85)]:
   ix=z[d.ix]
   print(k,int(ix.sum()),*[int(((v[d.ix]==d.t[:,None]).any(1)&ix&(d.y==1)).sum())for v in keys])
if __name__=='__main__':review()
