"""Independent ligand reconstruction, profile concordance and matched controls.

Every proposal is computed from the pre-existing training roster alone.
The packed cross-fit slate is a read-only address list. Neither its order,
length, membership nor overlaps affect nomination or normalisation.
"""
from alias_projection18 import *
import alias_projection18 as projection
NN=24
BASE_FIELDS=('nominal','cp_yes','cp_weak','w_yes','w_weak','broad','mass','coverage')
REAL=('joint','discordant','corrected')
FAKE=('joint_sham','discordant_sham','corrected_sham')
FIELDS=BASE_FIELDS+REAL+FAKE
CONTEXT=('similarity','separation','effective','records','peak','cutoff')
DIRECT=('nominal','corrected','corrected_sham')
WFILE=WHERE/'nominees.npz';EMAT=TMP/'evidence.npy'
RECORD=REPORT/'alias_votes.json';PREVIOUS=REPORT/'alias_projection.json'
SEED=9174241
def inputs():
 card=json.loads(PREVIOUS.read_text())
 assert card['configuration']['code']==sha(HERE/'alias_projection18.py')and card['configuration']['inputs']==PINS
 assert card['configuration']['implementation']['source']==sha(CPP)and card['configuration']['implementation']['include']==sha(INCLUDE)
 assert card['files'][RESULT.name]==sha(RESULT)and sha(FILE)==PINS[FILE.name]and card['source_labels']==0
 z=read(FILE,'lig','t','case','alias','eligible','flags','packed')
 y=read(RESULT,'weight','channels')
 assert tuple(y['channels'])==ARMS and y['weight'].shape==(N,WIDTH,len(ARMS))
 assert z['packed'].shape==(N,99)and z['eligible'].sum()==2117
 validate(z['packed'],z['eligible'],pad=True)
 return z,y['weight']
def tables(z):
 t,lig,c,f=z['t'],z['lig'],z['case'],z['flags']
 assert len(t)==len(lig)==len(c)and t.min()>=0 and z['eligible'][t].all()
 assert lig.min()>=0 and lig.max()<len(f)and np.all(np.diff(lig.astype('i8')*TGT+t)>0)
 degree=np.bincount(lig,minlength=len(f))
 den=np.maximum(1,degree[lig]).astype('f')**(-.38)
 ptr=np.r_[np.int64(0),degree.cumsum()]
 cp=(c&3)|((c>>2)&3)
 w=(c>>5)&3;b=(c&16)>0
 aa,rr=(cp==2),(cp==1)
 ww,uu=(w==2),(w==1)
 # Priority policy treats an opposing broad flag as uncertain when a
 # quantitative sign exists. B has no measured sign. In the W-positive
 # stratum randomise the quantitative-status tag, keeping every underlying
 # C/P and W vote, protein and ligand degree band exactly fixed.
 eligible=np.flatnonzero(ww)
 bands=np.log2(degree[lig[eligible]]).astype('i4')
 stratum=bands*TGT+t[eligible].astype('i4')
 order=np.argsort(stratum,kind='stable')
 rng=np.random.default_rng(SEED)
 random_order=np.lexsort((rng.random(len(stratum)),stratum))
 fake=cp.copy();fake[eligible[order]]=cp[eligible[random_order]]
 def histogram(v):
  return np.bincount(stratum*4+v[eligible],minlength=4*(int(stratum.max())+1))
 np.testing.assert_array_equal(histogram(cp),histogram(fake))
 assert np.all(cp[~ww]==fake[~ww])
 changed=np.count_nonzero(cp!=fake)
 truth=(aa.astype('f')-.38*rr)
 passive=.38*(b&(cp==0)&(w==0)).astype('f')
 nominal=truth+.68*ww-.26*uu+.38*b
 def annotation(code):
  same=ww&(code==2);cross=ww&(code==1)
  filtered=truth+passive+.68*(ww&(code==0))-.26*(uu&(cp==0))+.08*same-.16*cross
  return same,cross,filtered
 values=(nominal,aa,rr,ww,uu,b,np.ones(len(c),'f'),1./den,*annotation(cp),*annotation(fake))
 data=np.column_stack([val.astype('f')*den for val in values]).astype('f',copy=False)
 assert data.shape==(len(t),len(FIELDS))and np.isfinite(data).all()
 spec=dict(shuffled=int(changed),population=len(eligible),strata=len(np.unique(stratum)),
    conflicts=int(np.sum(ww&rr)),corroborations=int(np.sum(aa&ww)),seed=SEED,assignment=digest(fake))
 return dict(index=ptr,protein=t,values=data,eligible=z['eligible'],support=np.bincount(t,minlength=TGT),shuffle=spec)
def weights(ids,y):
 assert y.shape==(*ids.shape,len(ARMS))and y.dtype==np.float32
 live=(ids>=0)
 peak=y[:,:,0].max(1)
 boundary=-np.partition(-y[:,:,0],min(y.shape[1]-1,31),axis=1)[:,min(y.shape[1]-1,31)]
 span=(peak-boundary).clip(.08,.55)
 taper=np.exp(2.*(y[:,:,0]-peak[:,None])/span[:,None])*live
 a=y*np.sqrt(taper)[:,:,None]
 a[:,:,0]=taper
 total=a.sum(1,keepdims=True,dtype=np.float64)
 assert (total>0.).all()and not a[~live].any()
 a=(a/total).astype('f')
 return a,peak,span
def ballot(ids,y,packed,tables):
 n=len(ids);m=packed.shape[1]+NN;arm=len(ARMS)
 assert ids.shape[0]==len(packed)and ids.max()<len(tables['index'])-1
 iw,peak,span=weights(ids,y);live=ids>=0
 ptr=tables['index'];row,col=np.nonzero(live);gid=ids[row,col]
 counts=ptr[gid+1]-ptr[gid]
 starts=ptr[gid]-counts.cumsum()+counts
 pair=np.repeat(starts,counts)+np.arange(int(counts.sum()))
 seq=np.repeat(np.arange(len(gid)),counts)
 qr=row[seq];qc=col[seq];t=tables['protein'][pair]
 token,inv=np.unique(qr*TGT+t,return_inverse=True);inv=inv.ravel()
 raw=iw[qr,qc]
 fields=tables['values'][pair]
 # Only interaction coordinates with a historical vote enter the reduction.
 block=np.empty((len(token),arm,len(FIELDS)),'f')
 for a in range(arm):
  for k in range(len(FIELDS)):
   block[:,a,k]=np.bincount(inv,weights=raw[:,a]*fields[:,k],minlength=len(token))
 selected=np.empty((n,arm,len(DIRECT),10),'i2')
 context=np.empty((n,arm,len(CONTEXT)),'f')
 exposure=np.zeros((n,TGT),'f')
 for a in range(arm):
  context[:,a,:4]=np.column_stack((peak,span,1./np.sum(iw[:,:,a]**2,axis=1),
     np.bincount(qr,weights=raw[:,a],minlength=n)))
  for channel,key in enumerate(DIRECT):
   board=np.zeros((n,TGT),'f')
   board.ravel()[token]=block[:,a,FIELDS.index(key)]
   if not channel:
    # An unconditional shortlist. All three true/control geometries get
    # equal weight. Corrected annotations never change the fit slate.
    exposure+=np.maximum(board,0.)
   ix=np.argsort(-board,axis=1,kind='stable')[:,:10]
   scores=take(board,ix)
   selected[:,a,channel]=np.where(scores>0.,ix,-1)
   if not channel:context[:,a,4:]=scores[:,[0,-1]]
 proposed=np.argsort(-exposure,axis=1,kind='stable')[:,:NN]
 proposed=np.where(take(exposure,proposed)>0.,proposed,-1).astype('i2')
 validate(proposed,tables['eligible'],pad=True)
 slots=np.column_stack((packed,proposed))
 keys=np.arange(n,dtype='i8')[:,None]*TGT+slots
 loc=np.searchsorted(token,keys)
 out=np.zeros((n,m,arm,len(FIELDS)),'f2')
 if len(token):
  valid=(slots>=0)&(loc<len(token))&(token[loc.clip(max=len(token)-1)]==keys)
  out[valid]=np.arcsinh(100.*block[loc[valid]]).astype('f2')
 assert np.isfinite(context).all()and np.isfinite(out).all()and not out[slots<0].any()
 return out,dict(extra=proposed,direct=selected,context=context)
def test_block(z,y,tables):
 ids=z['alias'];v=z['packed']
 matrix,answer=ballot(ids,y,v,tables)
 order=np.array([2,0,1,0])
 extra,p=ballot(ids[order],y[order],v[order,::-1],tables)
 np.testing.assert_array_equal(extra[:,:v.shape[1]][:,::-1],matrix[order,:v.shape[1]])
 np.testing.assert_array_equal(extra[:,v.shape[1]:],matrix[order,v.shape[1]:])
 for k in answer:np.testing.assert_array_equal(p[k],answer[k][order])
 # Independent scalar accumulation for every matched and unmatched field.
 weight=weights(ids,y)[0]
 for i in range(min(3,len(ids))):
  rows=np.zeros((TGT,len(ARMS),len(FIELDS)),'d')
  for j,g in enumerate(ids[i]):
   if g<0:continue
   start,stop=tables['index'][g:g+2]
   for h in range(start,stop):
    rows[tables['protein'][h]]+=weight[i,j,:,None].astype('d')*tables['values'][h]
  slots=np.r_[v[i],answer['extra'][i]]
  good=slots>=0
  np.testing.assert_allclose(np.arcsinh(100.*rows[slots[good]]),matrix[i,good],rtol=.001,atol=.00005)
 log('independent evidence test and address invariance passed',len(ids),answer['extra'][:,:3].tolist())
 return answer
def main():
 assert ON_CX3
 tic=time.time()
 z,y=inputs();t=tables(z)
 assert t['shuffle']['conflicts']==64953 and t['shuffle']['shuffled']>0
 validate(z['packed'],z['eligible'],pad=True)
 sample=np.array([0,18,823])
 test_block({k:z[k][sample]for k in ['alias','packed']},y[sample],t)
 spec=dict(code=sha(Path(__file__)),projection=sha(PREVIOUS),registration=PINS[FILE.name],
    variants=ARMS,features=FIELDS,context=CONTEXT,direct=DIRECT,positions=NN,sham=t['shuffle'])
 key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
 shape=(N,99+NN,len(ARMS),len(FIELDS))
 path=EMAT.with_name(f'{key[:16]}.npy')
 path.parent.mkdir(exist_ok=True,parents=True)
 mat=np.lib.format.open_memmap(path,mode='w+',dtype='f2',shape=shape)
 results={}
 for start in range(0,N,192):
  sl=slice(start,min(start+192,N))
  vals,small=ballot(z['alias'][sl],y[sl],z['packed'][sl],t)
  mat[sl]=vals
  for k,v in small.items():results.setdefault(k,[]).append(v)
  if start%1920==0:log('concordance',sl.stop,round(time.time()-tic,2))
 mat.flush();del mat
 path.replace(EMAT)
 summary={k:np.concatenate(v)for k,v in results.items()}
 validate(summary['extra'],z['eligible'],pad=True)
 validate(summary['direct'].reshape(-1,10),z['eligible'],pad=True)
 output=compressed(WFILE,**summary,support=t['support'],fields=np.asarray(FIELDS),direct_names=np.asarray(DIRECT),
   arms=np.asarray(ARMS),context_names=np.asarray(CONTEXT))
 done('alias_votes',[output],configuration=spec,key=key,elapsed=round(time.time()-tic,2),
    matrix=sha(EMAT),shape=shape,queries=N,held_labels=0,
    filled=int((summary['extra']>=0).sum()),fully_ranked=(summary['direct']>=0).all(-1).sum(0).tolist())
 log('signed proposals',sha(output))
if __name__=='__main__':main()
