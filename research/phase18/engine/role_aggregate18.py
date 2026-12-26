"""Generate same independent direct features in 4 artificial and 1 real bank."""
from role_history18 import *
from role_chem18 import evidence,table as donor_table,DIRECT_FIELDS
ROSTER='433552f7eabd1806c1c13fe3a003bffe7ada54dbca2c9e73d6a4f06e20a88180'
BASE=O/'episodes/role'
def training_roster():
 f=PRIVATE/'publication/results/episodes/role/analogs.npz'
 r=signed_array(f,ROSTER)
 assert str(r['donors'])==DONORS
 assert np.array_equal(r['bank'][4],active_bank())
 assert np.all(r['bank'][:4].sum(0)[active_bank()]==3)
 return r
def panels(d,name):
 if name=='training':return d
 parts=[v for i,v in batches(name)]
 data={k:np.concatenate([v[k]for v in parts])for k in parts[0]}
 n=len(data['origin']);assert np.array_equal(data['origin'],np.arange(PANELS_LATE[name][1]))
 data['fold']=np.full(n,4,dtype='i4')
 return data
def proposals(models,d,start,end):
 ids=np.full((end-start,N_DIRECT),-1,'i4')
 z=np.zeros((len(ids),N_DIRECT,len(DIRECT_FIELDS)),'f2')
 for j,m in enumerate(models):
  which=np.flatnonzero(d['fold'][start:end]==j)
  for b in range(0,len(which),1024):
   loc=which[b:b+1024];idx=start+loc
   args=tuple(d[k][idx,:PREFIX]for k in ('index','sim','focus'))
   i,x=evidence(m,*args)
   ids[loc]=i;z[loc]=x
   if start==b==0:
    a,c=evidence(m,*[v[:1]for v in args])
    assert np.array_equal(a,i[:1])and np.array_equal(c,x[:1])
 assert (ids[:,0]>=0).all()
 return ids,z
def run():
 assert SCOPE=='publication'
 tag='role_pharmacology'
 if (J/(tag+'.json')).is_file():verified(tag);return
 tic=time.time();reg=training_roster();h=clean_history()
 models=[donor_table(h,m,len(h['index']))for m in reg['bank']]
 for i,m in enumerate(models):
  assert np.array_equal(np.diff(m['offset'])>0,reg['keep'][i])
  assert np.all(reg['bank'][i,m['rec']])
 file=M/'episodes/assay.npz'
 save(file,**models[-1],fields=np.array(DIRECT_FIELDS),roster=ROSTER,guard=GUARD)
 files=[file]
 for name in DOMAINS+('training',):
  panel0=panels(reg,name);n=len(panel0['origin']);dur=time.time()
  for j in range(0,n,8192):
   f=BASE/'direct'/name/f'c{j:06d}.npz';end=min(j+8192,n)
   ids,z=proposals(models,panel0,j,end)
   source=panel0['fold'][j:end]
   assert (reg['bank'][source[:,None],ids]|(ids<0)).all()
   save(f,ids=ids,direct=z,fold=source,origin=panel0['origin'][j:end],roster=ROSTER)
   files.append(f)
   if j%49152==0:stamp(name,end,round(time.time()-dur,1))
 done(tag,files,source=[BASIS23,ROSTER,INTERVALS],features=DIRECT_FIELDS,code=sha(Path(__file__)),
  chemistry=sha(Path(__file__).with_name('role_chem18.py')),seconds=time.time()-tic)
if __name__=='__main__':run()

