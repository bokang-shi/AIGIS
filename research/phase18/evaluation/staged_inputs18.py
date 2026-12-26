"""Independent reconstruction of the publication-vetoed development inputs."""
from panelio import *
from admitted18 import approved_training,signed
from supported18 import groupcheck,hash_arrays
from dataclasses import dataclass
from functools import lru_cache

PUB=BASE/'publication'
HELD=('prot0','family1')
OFF=('offaxis','offaxis_c34_clean','offaxis_bdb','offaxis_natural')
SUP='supported_late'
PANELS=HELD+(SUP,)+OFF
GATE=OUT/'publication_guard18.npz'
GATE_SHA='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
FULL='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
AXIS=20429
def journal(name,path):
 f=PUB/'journal'/(name+'.json')
 m=json.loads(f.read_text('utf8'))
 files={key.replace('\\','/'):v for key,v in m['files'].items()}
 assert files[path.relative_to(BASE).as_posix()]==sha(path)
 return m
@lru_cache(None)
def assets():
 assert sha(GATE)==GATE_SHA
 guard=load(GATE)
 a=load(REG/'full/axis.npz','acc','axis_sha256','t','legacy_to_row','legacy_seq_group','seq_group')
 assert len(a['acc'])==AXIS and str(a['axis_sha256'])==FULL
 s=get17()
 permit=guard['conservative_keep17']
 assert np.array_equal(~permit,np.isin(s['doc'],guard['doc_index']))
 y=np.full(len(permit),-1,'i1')
 y[permit]=approved_training(O/'study.npz',permit)
 return guard,a,s,y
@dataclass
class Sample:
 name:str
 back:np.ndarray
 source:str
 train:np.ndarray
 q:np.ndarray
 t:np.ndarray
 y:np.ndarray
 direct:np.ndarray
 legacy:np.ndarray
 scaffold:np.ndarray
 fold:np.ndarray
 component:np.ndarray
 scopes:dict
 study:np.ndarray
 report_pair:np.ndarray
 details:dict
 @property
 def n(self):return len(self.back)
def build(name,version='v2'):
 if name not in PANELS:raise ValueError('development task not admitted')
 guard,axis,s,sy=assets()
 held=name in HELD
 fit=name if held else ('bdb' if name=='offaxis_bdb' else 'common')
 path=OUT/f'{name}{"_held" if held else ""}.npz'
 prefix='conservative_'+name
 qgood=guard[prefix+'_query_keep'];pgood=guard[prefix+'_pair_keep'];rgood=guard[prefix+'_report_keep']
 back=np.flatnonzero(qgood)
 inverse=np.full(len(qgood),-1,'i4');inverse[back]=np.arange(len(back))
 fields=['q','t','report_pair','report_doc','doc_id','scaffold_group']
 d=load(path,*fields,*(('ix','hold','source_sha','axis_sha256')if held else ('train17',)))
 assert np.all(~pgood[d['report_pair']] | rgood)
 rgood=rgood & pgood[d['report_pair']]
 assert qgood[d['q'][pgood]].all()
 assert len(d['scaffold_group'])==len(qgood)
 q=inverse[d['q'][pgood]];t=d['t'][pgood];y=signed(path,pgood)
 n=len(back)
 assert q.min()>=0 and q.max()<n and np.all(np.diff(q.astype('i8')*AXIS+t)>0)
 if held:
  train0=load(O/f'{name}.npz','tr')['tr']
  hold=d['hold'];ix=d['ix'][back]
  assert np.isin(t,hold).all()
 else:
  train0=np.flatnonzero(d['train17'])
  hold=np.unique(t).astype('i4')
  ix=np.arange(n,dtype='i8')
 permit=train0[guard['conservative_keep17'][train0]]
 target=axis['legacy_to_row'][s['t']]
 tr=permit[target[permit]>=0]
 if name!=SUP:
  allhold=d['hold']if held else np.unique(d['t'])
  tr=tr[~np.isin(axis['seq_group'][target[tr]],axis['seq_group'][allhold])]
  assert not np.isin(axis['seq_group'][target[tr]],axis['seq_group'][hold]).any()
 if held:
  assert not np.isin(s['i'][tr],ix).any()
  assert not np.isin(s['doc'][tr],d['doc_id'][d['report_doc'][rgood]]).any()
 reg=load(REG/f'date/deploy/{fit}_training.npz','tr','guard')
 assert np.array_equal(reg['tr'],tr) and str(reg['guard'])==GATE_SHA
 assert (sy[tr]>=0).all()
 lig,x=np.unique(s['i'][tr],return_inverse=True)
 data=dict(lig=lig,ix=ix,target=target[tr],tr=tr,x=x.ravel().astype('i4'),label=sy[tr],t=t,q=q,y=y,hold=hold)
 source=groupcheck(data)
 receipt=journal('chemistry_'+name,PUB/f'results/admission/chem_{name}.npz')
 assert receipt['event_veto']==GATE_SHA and receipt['bank']==fit and receipt['panel']==name
 assert receipt['source']==source and receipt['axis']==FULL,(name,source,receipt['source'])
 directs=np.zeros(AXIS,bool);directs[target[tr]]=True
 assert (directs[t]==(name==SUP)).all()
 scaf=d['scaffold_group'][back]
 study=d['doc_id'][d['report_doc'][rgood]]
 rp=np.searchsorted(np.flatnonzero(pgood),d['report_pair'][rgood])
 assert np.array_equal(np.unique(rp),np.arange(len(q)))
 folds=np.full(n,-1,'i4');component=scaf.copy()
 d0=dict(panel=name,source_sha=source,fit=fit,fit_sha=receipt['fit'],panel_sha256=sha(path),rows=len(tr),
   direct_targets=int(directs.sum()),ligands=len(lig),queries=n,pairs=len(q),active=int(y.sum()),weak=len(y)-int(y.sum()),
   additional_direct=0,additional_direct_active=0,additional_direct_weak=0)
 scopes={'date':np.ones(len(q),bool)}
 if held:
  af=OUT/f'{name}_coassay.npz'
  c=load(af)
  assert c['source_sha']==d['source_sha'] and str(c['axis_sha256'])==FULL and c['panel_sha256']==sha(path)
  assert c['roster_sha256']==hash_arrays(c,['q','t','y','doc_id','report_pair','report_doc','report_ordinal'])
  assert guard['conservative_keep17'][c['report_ordinal']].all() and c['same_study'].all()
  assert np.isin(c['report_ordinal'],tr).sum()==0
  assert qgood[c['q']].all() and directs[c['t']].all()
  cq=inverse[c['q']]
  assert np.isin(cq,q).all()
  assert np.array_equal(c['y'][c['report_pair']],sy[c['report_ordinal']])
  assert np.array_equal(c['t'][c['report_pair']],target[c['report_ordinal']])
  assert np.array_equal(ix[cq[c['report_pair']]],s['i'][c['report_ordinal']])
  partnered=c['doc_id'][c['report_doc']]
  assert np.array_equal(partnered,s['doc'][c['report_ordinal']])
  same=pd.MultiIndex.from_arrays([q[rp],study])
  assert pd.MultiIndex.from_arrays([cq[c['report_pair']],partnered]).isin(same).all()
  qp=np.bincount(q[y==1],minlength=n)>0;cp=np.bincount(cq[c['y']==1],minlength=n)>0
  both=np.bincount(cq,minlength=n)>0
  study=np.r_[study,partnered];rp=np.r_[rp,c['report_pair']+len(q)]
  q=np.r_[q,cq];t=np.r_[t,c['t']];y=np.r_[y,c['y']]
  assert np.unique(q.astype('i8')*AXIS+t).size==len(q)
  scopes={'all':np.ones(len(q),bool),'both_measured':both[q],'both_positive':(qp&cp)[q],
    'held_only':~directs[t],'direct_only':directs[t]}
  d0.update(additional_direct=len(cq),additional_direct_active=int(c['y'].sum()),additional_direct_weak=int((1-c['y']).sum()))
  if version not in ('v1','v2'):raise ValueError(version)
  suffix='' if version=='v1'else '_v2'
  f=PUB/f'results/admission/folds{suffix}.npz';meta=journal('admission_folds'+suffix,f)
  d0['fold_sha']=sha(f)
  assert meta['panels'][name]['source']==source
  g=load(f,name,name+'_group')
  folds=g[name];component=g[name+'_group']
  assert folds.shape==component.shape==(n,)and set(folds.tolist())==set(range(5))
 elif name in OFF:
  p=OUT/f'{name}_identity.npz'
  ids=load(p)
  assert ids['panel_sha256']==sha(path) and str(ids['axis_sha256'])==FULL
  assert np.array_equal(ids['date_pair_keep'],pgood) and np.array_equal(ids['q'][pgood],d['q'][pgood])
  for k in ('identity','focus','novel','novel_focus','exclude_grant','novel_no_assembly','at1'):
   if k+'_pair_keep'in ids:scopes[k]=ids[k+'_pair_keep'][pgood]
  d0['identity_sha']=sha(p)
 else:
  extra=load(path,'novel','exact','focus')
  scopes=dict(all=np.ones(len(q),bool),novel=extra['novel'][pgood],exact=extra['exact'][pgood],biochemical=extra['focus'][pgood])
 return Sample(name,back,source,tr,q,t,y,directs,axis['t']>=0,scaf,folds,component,scopes,study,rp,d0)

def split_checks(a,b,strict=True):
 """Verify connected components and held cross-cohort isolation independently."""
 assert a.name=='prot0' and b.name=='family1'
 _,_,s,_=assets()
 key=load(OUT/'donor_keys.npz','conn','neutral','hfp','scaffold')
 ids=np.concatenate([s['ids'][load(OUT/f'{v.name}_held.npz','ix')['ix'][v.back]]for v in (a,b)])
 g=np.r_[a.component,b.component]
 fold=np.r_[a.fold,b.fold]
 qq=np.r_[a.q[a.report_pair],b.q[b.report_pair]+a.n]
 docs=np.r_[a.study,b.study]
 sc=np.where(key['scaffold'][ids]==b'',key['conn'][ids],key['scaffold'][ids])
 neutral=np.where(key['neutral'][ids]==b'',key['conn'][ids],key['neutral'][ids])
 items=dict(connected=(g,g,fold),connectivity=(key['conn'][ids],g,fold),neutral=(neutral,g,fold),
  scaffold=(sc,g,fold),publication=(docs,g[qq],fold[qq]),morgan=(key['hfp'][ids],g,fold),
  raw_neutral_cross=(np.r_[key['conn'][ids],neutral],np.r_[g,g],np.r_[fold,fold]))
 out=[]
 for name,(identity,group,ff)in items.items():
  df=pd.DataFrame(dict(key=identity,group=group,fold=ff)).groupby('key',sort=False)
  c=(df.group.nunique()>1);v=(df.fold.nunique()>1)
  if strict or name in ['connected','connectivity','scaffold','publication']:assert not c.any() and not v.any(),(name,int(c.sum()),int(v.sum()))
  crossed=np.isin(identity,v.index[v].to_numpy());n=a.n+b.n
  ix=np.flatnonzero(crossed) if name!='publication'else qq[crossed]
  out.append(dict(type=name,unique=len(c),spans_components=int(c.sum()),spans_folds=int(v.sum()),occurrences=len(identity),
   affected_queries=int(len(np.unique(ix%n)))))
 return out

if __name__=='__main__':
 a,b=(build(name)for name in HELD)
 print(pd.DataFrame(split_checks(a,b)).to_string(index=False))
 summary=[]
 for nm in PANELS:
  x=a if nm==a.name else b if nm==b.name else build(nm)
  summary.append(x.details)
  stamp(nm,x.n,len(x.q),x.source)
