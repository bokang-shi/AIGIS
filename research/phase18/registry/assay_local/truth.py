"""After the forecast lock, restrict all observations to signed development membership."""
from orders import *
from scipy.sparse.csgraph import connected_components
NOVELTY='d281527b6402c6db58ae7d2c5d3097d6edae7152049fae50e2d4a37ab3489dc6'
def closed():
 p=WORK/'forecast.json'
 r=item(p)
 check(r['rules']==rules()and r['rules']==item(pin(WORK/'choice.json',r['start'])))
 check(set(r['pinned'])==set(DATES_LOCAL))
 for name,h in r['pinned'].items():
  pin(WORK/(name+'_orders.json'),h)
  check_order(name)
 return sha(p)
def historical(s):
 a=cases(s.c)
 check(np.array_equal(a.ids,s.ids)and len(a.ids)==3220)
 # Exact measurement blocks for the eligible study + query + target only.
 z=allowed(2023)
 elig=(z['paper_year']>2021)&np.isin(z['i'],a.ids)&np.isin(z['doc'],a.doc)&np.isin(z['t'],a.t)
 code=a.ids[a.q].astype('i8')*N+a.t
 ix=np.argsort(code);keys=code[ix]
 src=z['i'][elig].astype('i8')*N+z['t'][elig]
 idx=np.searchsorted(keys,src).clip(max=len(code)-1)
 good=keys[idx]==src
 address=np.flatnonzero(elig)[good];j=ix[idx[good]]
 pair=np.unique(np.column_stack([a.q[j],z['doc'][address]]),axis=0)
 approved=np.unique(np.column_stack([a.u,a.doc]),axis=0)
 check(len(pair)<=len(approved)and
  np.isin(pair[:,0].astype('i8')*2000000+pair[:,1],approved[:,0].astype('i8')*2000000+approved[:,1]).all())
 check(np.array_equal(load(TRACE,'y')['y'][z['index'][address]],a.y[j]))
 cells=np.column_stack([j,z['doc'][address],z['ep'][address],z['assay_group'][address]])
 check(len(np.unique(cells,axis=0))==len(cells))
 return NS(q=a.q,t=a.t,y=a.y,doc=np.unique(np.column_stack((a.u,a.doc)),axis=0),
   cells=cells,keep=dict(all=np.ones(len(a.q),bool)),kind='exact source assay and endpoint')
def later(s):
 name=s.name;check(name in X_LATE)
 p=label_file(name)
 keys=['q','t','acc','report_doc','report_pair']
 keys+=['report_ep']if name=='supported_late'else['report_endpoint']
 d=load(p,*keys)
 raw=d['q'];idx=np.full(len(s.ids)+1024,-1,'i4');idx[s.ids]=np.arange(len(s.ids))
 good=idx[raw]>=0
 prefix='conservative_'+name
 f=load(pin(E/'publication_guard18.npz',GUARD),prefix+'_pair_keep',prefix+'_report_keep')
 rp=d['report_pair'];scope=f[prefix+'_report_keep'].copy()
 if name=='offaxis':
  proof=load(identity_file(),'identity_pair_keep','identity_report_keep','novel_pair_keep')
  good&=proof['identity_pair_keep'];scope&=proof['identity_report_keep']
 check(f[prefix+'_pair_keep'][good].all())
 scope&=good[rp]
 q=idx[raw[good]];t=d['t'][good].astype('i4')
 check(np.array_equal(np.unique(q),np.arange(len(s.ids)))and np.all(s.c.history.risk[t]==(name=='offaxis')))
 check(np.array_equal(get_axis().acc[t],d['acc'][good]))
 check(len(np.unique(q.astype('i8')*N+t))==len(t))
 # Read response signs after membership and target identity have passed.
 y=load(p,'y')['y'][good].astype('i4')
 check(np.isin(y,[0,1]).all())
 count=(int(y.sum()),len(np.unique(q[y==1])))
 check(count==((1977,1930)if name=='offaxis'else (43699,38046)))
 g=np.full(len(raw),-1,'i4');g[good]=np.arange(len(t))
 j=g[rp[scope]];doc=d['report_doc'][scope]
 check(j.min()>=0)
 papers=np.unique(np.column_stack((q[j],doc)),axis=0)
 check(np.array_equal(np.unique(papers[:,0]),np.arange(len(s.ids))))
 if name=='supported_late':
  label=d['report_ep'][scope];kind='study and exact endpoint, assay not available'
 else:
  label=d['report_endpoint'][scope];kind='study and affinity/inhibition lane, assay and exact endpoint unavailable'
 _,ep=np.unique(label,return_inverse=True);ep=ep.ravel()
 cells=np.unique(np.column_stack((j,doc,ep,np.zeros_like(j))),axis=0)
 masks=dict(all=np.ones(len(q),bool))
 if name=='offaxis':
  nov=load(pin(E/'novelty18.npz',NOVELTY),'axis_sha256','panel_sha256','no_earlier_target_or_chemical','no_earlier_chemical_or_scaffold')
  check(str(nov['axis_sha256'])==AX and str(nov['panel_sha256'])==PIN_LABEL[name])
  masks['fresh']=nov['no_earlier_chemical_or_scaffold'][good]
  masks['novel']=(nov['no_earlier_target_or_chemical']&proof['novel_pair_keep'])[good]
  check((~masks['novel']|masks['fresh']).all())
 return NS(q=q,t=t,y=y,doc=papers,cells=cells,keep=masks,kind=kind)
def evidence(s):
 gate=closed();ref=check_order(s.name);check(ref['source']==s.proof)
 d=historical(s)if s.name==EARLY else later(s)
 d.name=s.name;d.gate=gate;d.n=len(s.ids)
 assert d.y.ndim==1
 # Papers linked by the same query always stay together.
 i,j=d.doc.T
 _,rev=np.unique(j,return_inverse=True);j=rev.ravel()+d.n
 g=csr_matrix((np.ones(len(i)),(i,j)),shape=(int(j.max())+1,)*2)
 _,groups=connected_components(g,directed=False)
 d.group=groups[:d.n]
 # Tighter blocks connect a protein's distinct papers as well as shared molecules.
 _,v=np.unique(d.t,return_inverse=True)
 i=np.r_[i,d.q];j=np.r_[j,v.ravel()+g.shape[0]]
 g=csr_matrix((np.ones(len(i)),(i,j)),shape=(int(j.max())+1,)*2)
 _,allg=connected_components(g,directed=False)
 d.target_blocks=allg[:d.n]
 return d
def signature(d):
 return dict(gate=d.gate,name=d.name,scope=d.kind,rows=d.n,registered=digest(np.column_stack((d.q,d.t,d.y))),
  documents=digest(d.doc),cells=digest(d.cells),masks={name:digest(mask)for name,mask in d.keep.items()})
def obtain_scores(name,device):
 s=surface(name);d=evidence(s);m=Model(s.c,device)
 check(m.signature==check_order(name)['engine'])
 p=WORK/(name+'_scores.npz')
 values={};begin=time.time()
 for i in range(0,d.n,BATCH_LOCAL):
  ix=np.flatnonzero((d.q>=i)&(d.q<i+BATCH_LOCAL))
  if not len(ix):continue
  r=m.predict(s.x[i:i+BATCH_LOCAL])
  v=m.pairs(r,d.q[ix]-i,d.t[ix])
  if not values:values={k:np.full(len(d.q),np.nan,'f')for k in v}
  for k,z in v.items():values[k][ix]=z
  if not i%(BATCH_LOCAL*40):log('paired',name,i,d.n,'elapsed',round(time.time()-begin,1),'peak',status())
 check(all(np.isfinite(z).all()for z in values.values()))
 room(9*2**20)
 save(p,**values)
 note(p.with_suffix('.json'),dict(code=sha(Path(__file__)),surface=signature(d),scores=sha(p),engine=m.signature,device=device))
 log('verified pairs',name,len(d.q),'responses',len(values),'bytes',p.stat().st_size,'peak',status(),'device',m.gpu.peak()if m.gpu else 0)
if __name__=='__main__':
 if sys.argv[1]=='verify':
  for name in DATES_LOCAL:
   d=evidence(surface(name))
   log(d.name,len(d.q),int(d.y.sum()),len(d.cells),len(np.unique(d.group)),len(np.unique(d.target_blocks)))
 else:obtain_scores(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else'cpu')

