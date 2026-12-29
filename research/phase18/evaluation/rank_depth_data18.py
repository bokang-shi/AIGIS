"""Receipt checks and outcome-separated inputs for the held wide experiment."""
from rank_guard_ci18 import *
import wide_orders18 as wide
import rank_corroborate18 as correction
from functools import lru_cache

OLDER=wide.REMOTE
DELIVERY=wide.GEOMETRY
XFR=('consensus','composite','relative_mixed')
SUB=('report','sign','active','listwise','conditional','guarded','relative','relative_no_sign','relative_guarded')
STORE=OUT/'depth'
@lru_cache(None)
def proof():
 source,meta=wide.proof()
 link=sha(REG/'geometry/align/links.npz')
 a=sm.load(H/'corroborate_sources.json')
 for k,v in a['code'].items():assert sha(H/k)==v
 assert sha(H/'guard_parity.json')==a['parity']
 return source,meta,link,a

def committed(name):
 if name not in HELD:raise ValueError('Only the two approved held development panels')
 file=OLDER/f'journal/wideblocked_{name}.json'
 return file.is_file()and(OLDER/f'results/wideblocked/{name}/protected.npz').is_file()

def wide_inputs(s):
 name=s.name
 assert committed(name)
 sample,meta,link,a=proof()
 records=[wide.verify_receipt(name,fold,j,OLDER,sample,meta,link)for fold in range(5)for j in range(4)]
 master=OLDER/f'journal/wideblocked_{name}.json'
 log=sm.load(master);pre=records[0]['preparation']
 assert log['models']==[u['receipt']for u in records]
 assert log['preparation']==pre
 f=OLDER/f'results/wideblocked/{name}/protected.npz'
 assert sha(f)==log['files']['publication/results/wideblocked/'+name+'/protected.npz']
 # No synchronous or label-routed field is admitted. Names whose mode is
 # diagnostic are never used to form, choose, or score a proposal here.
 z=load(f,'name','axis','source','original','supported','origin','fold','names','top')
 assert name==str(z['name'])and str(z['axis'])==FULL and str(z['source'])==s.source
 for k,v in [('fold',s.fold),('origin',s.back),('supported',s.direct)]:sm.same(z[k],v)
 names=list(z['names'])
 def choose(rule,mode,width):
  if mode not in ('protected','transfer_only'):raise ValueError(mode)
  return z['top'][names.index(wide.key(rule,width,mode))].copy()
 raw=z['original'].copy()
 w12=choose('relative_no_sign','protected',12)
 c12=choose('consensus','protected',12)
 c184=choose('consensus','protected',184)
 selected=np.stack([choose(m,'transfer_only',184)for m in XFR],1)
 protected=np.stack([choose(m,'protected',184)for m in SUB],1)
 del z
 evidence=next(v for v in meta['inputs']if v['panel']==name)
 archive=sm.load(BASE/'ops/workstationWide1.json')
 def feature(folder,key,*cols):
  path=DELIVERY/folder/(name+'.npz')
  digest=sha(path)
  assert digest==archive['workstation/'+path.relative_to(BASE).as_posix()]['sha256']
  if key:assert digest==evidence[key]
  data=load(path,'query_origin','fold','axis_sha256','source_sha','ids',*cols)
  sm.same(data.pop('query_origin'),s.back);sm.same(data.pop('fold'),s.fold)
  assert str(data.pop('axis_sha256'))==FULL and str(data.pop('source_sha'))==s.source
  return data,digest
 z,slate=feature('slates','base','slot','preserve')
 y,extra=feature('extras','extra','score','positive','weak')
 u,indicator=feature('indicators',None,'positive','weak','score')
 sm.same(raw,z.pop('preserve')[:,:10])
 sm.same(u['ids'],z['ids'])
 ids=np.column_stack([z['ids'],y['ids']])
 assert ids.shape==(s.n,184)and wide.sha_array(ids)==evidence['roster']
 assert (ids[:,:160]>=0).all() and not s.direct[ids[ids>=0]].any()
 scores={k:np.column_stack([u[k],y[k]])for k in ('score','positive','weak')}
 del u,y
 assert not s.direct[selected].any()
 for v in (protected,w12[:,None,:],c12[:,None,:],c184[:,None,:]):
  roles=s.direct[v]
  sm.same(roles,np.broadcast_to(s.direct[raw][:,None,:],v.shape))
  sm.same(v[roles],np.broadcast_to(raw[:,None,:],v.shape)[roles])
 for start in range(0,s.n,512):
  q=slice(start,start+512)
  sorted_ids=np.sort(ids[q],axis=1)
  assert not ((sorted_ids[:,1:]>=0)&(np.diff(sorted_ids,axis=1)==0)).any()
  for v in (protected[q],selected[q],w12[q,None,:],c12[q,None,:],c184[q,None,:]):
   assert (np.diff(np.sort(v,axis=2),axis=2)>0).all()
   where=(ids[q,None,None,:]==v[:,:,:,None]).any(3)
   assert (where|s.direct[v]).all()
 info=dict(panel=name,source=s.source,rows=s.n,preparation=pre,model=log['models'],commit=sha(master),
    fitsha=sha(f),slate=slate,extra=extra,indicator=indicator)
 return dict(plain=raw,narrow=w12,consensus12=c12,consensus184=c184,top=selected,heads=protected,ids=ids,slot=z['slot'],**scores),info

def panel_data(name,m):
 if not committed(name):raise FileNotFoundError('Awaiting signed wide orders '+name)
 s,d,src=data(name,m)
 w,info=wide_inputs(s)
 o=ledger(s,d,src,sm.load(H/'guard_parity.json'))
 arch=proof()[3]
 cert=next(q for q in arch['panels']if q['panel']==name)
 z=correction.confirm(d['p'],s.direct,d['ids'],d['v'],d['union'],d['scores'],o['guard_fixed'],o['guard_fixed_active'])
 for k,v in z.items():assert sm.stamp(v.astype('i4'))==cert['hashes'][k]
 assert cert['sha']==s.source
 sm.same(np.sort(w['ids'][:,:12]),np.sort(d['union'][:,1]))
 for order in (d['p'],d['base'],z['corroborate'],w['narrow'],w['plain']):
  assert ((order[:,:,None]==w['ids'][:,None,:12]).any(2)|s.direct[order]).all()
 info.update(corroboration=sha(H/'corroborate_sources.json'),teacher=cert['hashes']['teacher'],breadth=cert['hashes']['breadth'])
 return s,dict(**w,teacher=d['p'],breadth=d['base'],corrected=z['corroborate'],guard=o['guard_fixed'],
        omitted=d['omit'],union=d['union'],c=d['scores']),info

if __name__=='__main__':
 s,d,proofs=panel_data('prot0',signature());stamp(s.name,s.n,sum(k.nbytes for k in d.values())>>20)
