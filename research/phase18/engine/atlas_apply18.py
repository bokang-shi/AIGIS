"""Paired full-catalogue development replay for the archived external cases."""
from atlas18 import *
from atlas_policy18 import RULING,rule
PINS=dict(offaxis=('5acb789061734a188d063129acf8636c4f36c91ce9715b516886b402f2623914',
 'c896a7d02b5be71367a8e0f6b8b3b26096b195a5aea7125fef2fda621f063faa',
 'e0eda10db62cf08fa2ed2661ea559c21fc726f929dcb6871fcbc21a416565cc0',
 '9627f19fcd532e9b45ae9f5de305115598becceb9d2d8d4f3db974a359350475'),
 supported_late=('86be039786bf3ac6278e4bc8995f33d81b2a9a1438c280b2573d4efcc8616fd1',
 'cda996ed7a55970c22ab65f43fe2a231d7c91d45c6cb45aced221dadc812dd70',
 '55cd1d6cb44515c3893d3be63531b4cb2e8eb5a2f442a7eea27a591874388caa',
 'c4442f49c456575e9ecf1d32d7fa6b81aeb38bc31105eca3d1e2e87eaf5e7d23'))
def baseline(name):
 a,b,c,d=PINS[name];p=PRIVATE/'publication/results'
 def anchored(key,src,col):
  f=p/key/(name+'.npz');assert sha(f)==src,(f,sha(f))
  z=read(f,'source_sha','query_origin','axis_sha256',col)
  assert str(z['axis_sha256'])==str(axis()['axis_sha256'])
  assert np.array_equal(z['query_origin'],np.arange(PANELS_LATE[name][1]))
  return z[col],str(z['source_sha'])
 mixed,src=anchored('switch',a,'breadth');chem,h=anchored('staged',b,'chemical_combined');assert h==src
 files=sorted((p/'ligands'/name).glob('b*.npz'))
 assert hashlib.sha256(''.join(sha(f)for f in files).encode()).hexdigest()==c
 sims=[]
 for f in files:
  t=read(f,'sim','ref');assert str(t['ref'])==src
  sims.append(t['sim'][:,0,:])
 art=PRIVATE/'publication/journal'/('confirmed23_strict_'+name+'.json')
 assert sha(art)==d
 v=load(art);assert v['approval']==CONFIRM and v['query']==PANELS_LATE[name][0]
 def get(kind):
  f=p/'atlas'/name/('strict_'+kind+'.npz')
  assert {a.replace(chr(92),'/'):b for a,b in v['files'].items()}[f.relative_to(PRIVATE).as_posix()]==sha(f)
  return read(f,'values','unsupported','extra_values','nearest','omitted')
 return chem,mixed,np.concatenate(sims),get('corrected'),get('decoy')
def apply(name):
 tag='atlas_decision_'+name
 if (J/(tag+'.json')).is_file():verified(tag);return
 known=active_bank();chem,mixed,sim,real,perm=baseline(name)
 out={};data={};sub=np.array([0,16,len(chem)//2,len(chem)-1,16,0])
 for prefix,contact in (('',real),('shuffle_',perm)):
  for label in RULING:
   a,b,d=rule(chem,mixed,known,sim[:,0],contact,label)
   a2,b2,_=rule(chem[sub],mixed[sub],known,sim[sub,0],{k:x[sub]for k,x in contact.items()},label)
   assert np.array_equal(a[sub],a2)and np.array_equal(b[sub],b2)
   k=prefix+label
   out[k]=a;out[k+'_prior']=b
   data.update({k+'_'+u:r for u,r in d.items()})
 f=O/'atlas/policy'/(name+'.npz')
 save(f,**out,**data,aliases=real['omitted'],query=PANELS_LATE[name][0],pins=np.array(PINS[name]))
 done(tag,[f],approval=CONFIRM,policy=sha(Path(__file__).with_name('atlas_policy18.py')),code=sha(Path(__file__)),
  pins=PINS[name],roster=PANELS_LATE[name][0],rules=RULING)
if __name__=='__main__':
 assert SCOPE=='publication'
 for n in DOMAINS:apply(n)

