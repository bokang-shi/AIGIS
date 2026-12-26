"""Registered query-only surfaces and response-free candidate paths."""
from increment import *
sys.path.insert(0,str(HERE_HPA.parent/'alloc_late'))
from bridge import positions,PIN_LABEL,label_file,identity_file

from complement import MIX,POLICIES
DATES_LOCAL=(EARLY,'offaxis','supported_late')
X_LATE={name:item(pin(BASE/'publication/journal'/('horizon_support_'+name+'.json'),item(pin(PINS_FILE,PINS))['horizon_support_'+name]))['meta']['vector']for name in ('offaxis','supported_late')}
MIX_PINS={**MIX,'supported_late':'b4640c013a08bd3c7cfb614449bd145e31dbe6302b1c3b4a00279e074d11b329'}
MARKET_PATH=BASE/'publication/results/market/selected.npz'
def surface_date(name):
 check(name in DATES_LOCAL)
 return name if name==EARLY else FINAL
def gate(c,name):
 check(c.date==surface_date(name))
 if name==EARLY:
  ids,orig=query_registry(c)
  check(len(ids)==3220)
  return ids,orig
 allrows,valid=positions(name)
 chosen=allrows[valid]
 data=load(pin(MARKET_PATH,MARKET),'arm','origin')
 pos=data['origin'][data['arm']==(name=='offaxis')]
 check(len(pos)==(2651 if name=='offaxis'else 45100))
 check(np.array_equal(pos,chosen)and np.min(np.diff(pos))>0)
 z=load(label_file(name),'conn','neutral','hfp','scaffold')
 check(not_seen({k:v[pos]for k,v in z.items()},c.keys).all())
 return pos,pos
def incoming(c,name,ids):
 d=surface_date(name)
 if name==EARLY:return encode_ids(ids,params_cache(d))
 features=E/(name+'_features.npz')
 p=load(pin(features,X_LATE[name]),'molecule','panel_sha256','valid')
 check(str(p['panel_sha256'])==PIN_LABEL[name]and p['valid'][ids].all())
 bits=load(label_file(name),'five')['five']
 x=np.empty((len(ids),DIMS),'f2');cfg=params_cache(d)
 for j in range(0,len(ids),STRIDE):
  i=ids[j:j+STRIDE]
  x[j:j+len(i)]=encode(p['molecule'][i],bits[i],cfg)
 return x
def params_cache(d):
 p=WORK/(d+'_weights.npz');r=item(p.with_suffix('.json'))
 check(r['code']==code())
 return load(pin(p,r['data']),'center','scale','sketch')
def source64(c,name,ids):
 check(name in X_LATE)
 k='horizon_support_'+name
 h=item(pin(PINS_FILE,PINS))[k]
 r=item(pin(BASE/'publication/journal'/(k+'.json'),h))
 check(r['meta']['geometry']==c.manifest and r['meta']['panel']==PIN_LABEL[name]and r['meta']['bank']==TRAIN)
 [(p,s)]=r['files'].items()
 z=load(pin(BASE/p.replace(chr(92),'/'),s),'ids','origin')
 check(np.array_equal(z['origin'][ids],ids))
 t=z['ids'][ids].astype('i2')
 check(t.shape==(len(ids),64)and (np.diff(np.sort(t,axis=1),axis=1)>0).all()and np.isin(t,c.all_donors).all())
 return t,h
def anchors(name,ids):
 # The same-period cohort head is explicitly outside scope.
 d=load(pin(MARKET_PATH,MARKET),'arm','origin',*ARMS)
 i=d['arm']==(name=='offaxis');check(np.array_equal(d['origin'][i],ids))
 out={k:d[k][i]for k in ARMS}
 for t in out.values():check(t.shape==(len(ids),10)and t.min()>=0 and t.max()<N and np.all(np.diff(np.sort(t,axis=1),axis=1)>0))
 return out
def mixed(c,name,ids):
 tag='forward'if name==EARLY else name
 p=BASE/'publication/journal'/('horizon_mix_'+tag+'.json')
 r=item(pin(p,MIX_PINS[name]));check(r['independent']and len(r['authority'])==15)
 [(f,s)]=[(k,v)for k,v in r['files'].items()if k.endswith('.npz')]
 f=pin(BASE/f.replace(chr(92),'/'),s)
 take=list(POLICIES)if name!='supported_late'else []
 if name!=EARLY:take.append('complete_change')
 idx=slice(None)if name==EARLY else ids
 with np.load(f,allow_pickle=False)as h:
  check(np.array_equal(h['origin'][idx],ids))
  out={k:h[k][idx]for k in take}
 for t in out.values():
  check(t.shape==(len(ids),184)and t.min()>=0 and t.max()<N and c.history.risk[t].all())
  check((np.diff(np.sort(t,axis=1),axis=1)>0).all())
 return out
def pools(c,name,ids):
 mix=mixed(c,name,ids)
 raw={k:mix[k]for k in POLICIES if k in mix};authority={}
 if name!=EARLY:
  measured,h=source64(c,name,ids)
  unknown=mix['complete_change']
  authority=dict(recipe=h,orders=MARKET,query=X_LATE[name],identity=PIN_LABEL[name])
  for k,z in anchors(name,ids).items():
   def top(x):
    v=x[:,:14]
    other=np.ones(v.shape,bool)
    for j in range(10):other&=v!=z[:,j,None]
    return v[other&(np.cumsum(other,axis=1)<=4)].reshape(len(z),4)
   raw[k]=np.column_stack((z,top(measured),top(unknown)))
   check((np.diff(np.sort(raw[k],axis=1),axis=1)>0).all())
 authority.update(mixture=MIX_PINS[name],history=c.manifest)
 return raw,authority
def surface(name):
 d=surface_date(name);c=cut(d)
 ids,rows=gate(c,name);x=incoming(c,name,ids);p,proof=pools(c,name,ids)
 proof.update(ids=digest(ids),rows=digest(rows),query_encoding=digest(x),lists={k:digest(v)for k,v in p.items()})
 log('prepared',name,len(ids),list(p),'peak',status())
 return NS(name=name,date=d,c=c,ids=ids,rows=rows,x=x,p=p,proof=proof)
if __name__=='__main__':
 for name in DATES_LOCAL:
  q=surface(name)
  log(name,digest(q.ids),'shape',q.x.shape,'peak',status())
  del q;gc.collect()

