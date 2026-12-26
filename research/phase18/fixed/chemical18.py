"""Build an edit- and scaffold-aware historical ligand panel for the fixed benchmark.

Fingerprint-only neighbours and edit matches are separate nomination sources.
No candidate or structural match depends on measured development outcomes.
"""
from bench import *
from edit_index import FOLDER,H,TOTAL,HIST,STEP,QUERIES,SOURCE
from scipy import sparse
from aigis.phase15.molecular.assets import Assets
import gc
ASSET=Assets(R)
EXTRA=64
K=384
COUNT=np.asarray([int(v).bit_count()for v in range(256)],'u1')
def aggregation_order(smoke=False):
 order=read(C/'response/dice_384.npz','ids','sim')
 idx=order['ids'];sim=order['sim']
 assert idx.shape==sim.shape==(N,K)
 assert np.isfinite(sim).all()and np.all(np.diff(sim,axis=1)<=0)
 assert 0<=idx.min()and idx.max()<H
 assert np.all(np.diff(np.sort(idx,1),axis=1)>0)
 return idx,sim
def metadata(smoke):
 finished=FOLDER/'complete.json'
 if not smoke and not finished.is_file():raise RuntimeError('Index still being assembled')
 base=sorted(FOLDER.glob('r*.npz'))
 if smoke:base=base[:18]
 if not smoke:
  jobs=json.loads(finished.read_text())['output_hashes']
  assert len(jobs)==len(base)
 status=np.full(TOTAL,-1,'i1');desc=np.zeros((TOTAL,10),'f')
 scaffold=np.zeros((TOTAL,2),'V16');order=[];counts=[]
 for path in base:
  if not smoke:assert sha(path)==jobs[str(int(path.stem[1:]))]
  z=read(path,'desc','scaffold','status','ids','ncut');q=z['ids']
  assert (status[q]<0).all()and len(np.unique(q))==len(q)
  status[q]=z['status'];desc[q]=z['desc'];scaffold[q]=z['scaffold'];order.append(q);counts.append(z['ncut'])
 if not smoke:assert (status>=0).all()
 assert (status[H:]>=0).all()
 # Query keys only. Historical fragments are screened against these keys before storage.
 qk=[];qr=[];qs=[];qc=[]
 def entries(path,ids,count):
  z=read(path,'edits','sub','core')
  ligand=np.repeat(ids,count)
  assert len(ligand)==len(z['edits'])
  return ligand,z['edits'],z['sub'],z['core']
 for path,ids,count in zip(base,order,counts):
  if ids.max()<H:continue
  u,key,sub,core=entries(path,ids,count);test=u>=H
  qk.append(key[test]);qr.append(u[test]-H);qs.append(sub[test]);qc.append(core[test])
 qkey,qid,qsub,qcore=[np.concatenate(seq)for seq in (qk,qr,qs,qc)]
 key,inv=np.unique(qkey,return_inverse=True);inv=inv.ravel().astype('i4')
 rk=[];rr=[];rs=[];rc=[]
 for path,ids,count in zip(base,order,counts):
  if ids.min()>=H:continue
  u,k,s,c=entries(path,ids,count);pos=np.searchsorted(key,k).clip(max=len(key)-1)
  ok=(u<H)&(key[pos]==k)
  if ok.any():rk.append(pos[ok]);rr.append(u[ok]);rs.append(s[ok]);rc.append(c[ok])
 kk,rid,rsub,rcore=[np.concatenate(seq)for seq in (rk,rr,rs,rc)]
 order0=np.argsort(kk,kind='stable')
 ptr=np.r_[0,np.cumsum(np.bincount(kk,minlength=len(key)))]
 q0=[];r0=[];size=[];left=[];right=[]
 for k in np.where(ptr[inv+1]>ptr[inv])[0]:
  hit=order0[ptr[inv[k]]:ptr[inv[k]+1]]
  hit=hit[rsub[hit]!=qsub[k]]
  if not len(hit):continue
  assert np.all(rcore[hit]==qcore[k])
  q0.append(np.full(len(hit),qid[k],'i4'));r0.append(rid[hit]);size.append(rcore[hit]);left.append(rsub[hit]);right.append(np.full(len(hit),qsub[k],dtype='V16'))
 if not q0:raise ValueError('No single-edit analogues recovered')
 q0,r0,size,left,right=[np.concatenate(seq)for seq in (q0,r0,size,left,right)]
 key=q0.astype('i8')*H+r0
 unique,ix=np.unique(key,return_inverse=True);ix=ix.ravel()
 kref=np.zeros(len(unique),'i1');np.maximum.at(kref,ix,size)
 q,t=np.divmod(unique,H)
 assert (kref>0).all()and (status[t]==0).all()and (status[q+H]==0).all()
 num=desc[q+H,0]+desc[t,0]
 mmp=(2*kref.astype('f')/num)
 assert (mmp>=.549).all()and (mmp<1.).all()
 log('single-edit pairs',len(q),np.unique(q).size,'queries',np.unique(t).size,'donors')
 return status,desc,scaffold,q,t,mmp
def join_pool(status,desc,scaffold,q,t,mmp,base):
 # Expand with every exact single-edit donor until the bounded tail is full.
 # Rare scaffold matches have second priority. Match quality is independent of outcomes.
 size=np.maximum(desc[:,0],1.)
 rare=sparse.csr_matrix((mmp,(q,t)),shape=(N,H))
 mask=scaffold[:,0]!=np.void(b'\0'*16)
 keys=np.unique(scaffold[H:,0][mask[H:]])
 target=np.flatnonzero(mask[:H]);hits=np.searchsorted(keys,scaffold[target,0]).clip(max=len(keys)-1)
 take0=keys[hits]==scaffold[target,0]
 groups=hits[take0];match=target[take0][np.argsort(groups,kind='stable')]
 ptr=np.r_[0,np.cumsum(np.bincount(groups,minlength=len(keys)))]
 inv=np.searchsorted(keys,scaffold[H:,0]).clip(max=len(keys)-1)
 z=np.full((N,K+EXTRA),-1,'i4');z[:,:K]=base
 cover=np.zeros_like(z,'f');kind=np.zeros_like(z,'i1');kind[:,:K]=1
 log('scaffold hits',len(groups),'reference matches')
 for i in range(N):
  profile=desc[i+H];p=inv[i]
  near=match[ptr[p]:ptr[p+1]] if mask[i+H] and ptr[p+1]-ptr[p]<=192 else []
  a,b=rare.indptr[i:i+2];m=rare.indices[a:b];score=rare.data[a:b]
  candidates=np.r_[m, np.asarray(near,dtype='i4')]
  if len(candidates):
   seen=set(base[i].tolist())
   count=K
   dose=np.where(np.arange(len(candidates))<len(m),1.,0.)+size[candidates]*0.
   dose[:len(m)]+=score
   dose-=.22*np.abs(np.log(size[i+H]/size[candidates]))
   for no in np.argsort(-dose,kind='stable'):
    v=candidates[no]
    if v in seen:continue
    z[i,count]=v;kind[i,count]=2 if no<len(m)else 3;count+=1;seen.add(v)
    if count==z.shape[1]:break
  if len(m):
   key=np.searchsorted(m,z[i]).clip(max=len(m)-1)
   cover[i]=np.where(m[key]==z[i],score[key],0.)
 assert np.all(((kind>0)==(z>=0)))and np.all(cover[kind==2]>0)
 return z,kind,cover
def chemistry(idx,sim,kind,cover,desc,scaffold,smoke=False):
 n=len(idx);packed=np.load(HIST,mmap_mode='r');dev=read(QUERIES,'five')['five']
 selfcount=np.zeros((H,5),'f')
 for a in range(0,H,8192):selfcount[a:a+8192]=COUNT[packed[a:a+8192]].sum(-1)
 querycount=COUNT[dev].sum(-1).astype('f')
 values={k:np.zeros_like(idx,'f')for k in ('r2','avg','tversky','reverse','native','spread','max','pairs','descriptor')}
 plain=np.zeros_like(idx,'?');generic=plain.copy()
 for s in range(0,n,168):
  sl=slice(s,min(s+168,n));i=idx[sl];ok=i>=0;valid=ok&(desc[i,0]>0)&(desc[H:][sl,0:1]>0)
  # Matched broad fingerprints define additional analogues on the existing 5-view scale.
  count=np.zeros((*i.shape,5),'f')
  for j in range(5):
   count[:,:,j]=COUNT[packed[i,j,:]&dev[sl,j,None,:]].sum(-1)
  nq=querycount[sl,None,:];nr=selfcount[i]
  tan=count/(nq+nr-count).clip(1.)
  direct=count/(.76*nq+.24*nr).clip(1.)
  reverse=count/(.24*nq+.76*nr).clip(1.)
  dc=2*count/(nq+nr).clip(1.)
  granularity=np.asarray([8.,2.,1.,52.,4.,1.5,1.5,.27,3.,1.],'f')
  dist=np.mean(np.abs(desc[H:][sl,None,:]-desc[i])/granularity,axis=2)
  coll=dict(r2=tan[:,:,0],avg=tan.mean(2),native=dc.mean(2),spread=tan.std(2),max=tan.max(2),
    tversky=direct.mean(2),reverse=reverse.mean(2),pairs=tan[:,:,3],descriptor=np.where(valid,np.exp(-dist),0.))
  for k,v in coll.items():values[k][sl]=np.where(ok,v,0.)
  for j,match in enumerate((plain,generic)):
   c=scaffold[H:][sl,j,None]
   match[sl]=valid&(c!=np.void(b'\0'*16))&(c==scaffold[i,j])
  if s%3360==0:log('structural alignment',s,n)
 err=abs(values['native'][:,:K]-sim)
 log('native Dice alignment',np.quantile(err,[.5,.95,1]))
 # The existing five-view Dice bank is reproduced independently for every returned ligand.
 assert float(err.max())<5.e-6
 values['native'][:,:K]=sim
 return dict(ids=idx,kind=kind,coverage=cover.astype('f2'),plain=plain,generic=generic,
   **{k:v.astype('f2')for k,v in values.items()})
def construct(smoke=False):
 z=metadata(smoke)
 status,desc,scaffold,q,t,mmp=z
 ids,sim=aggregation_order()
 ref,kind,cover=join_pool(*z,ids)
 n=256 if smoke else len(ids)
 vals=chemistry(ref[:n],sim[:n],kind[:n],cover[:n],desc,scaffold,smoke)
 assert np.isfinite(vals['avg']).all()and (vals['native'][:,:K]>0).all()
 if smoke:
  log('quick trial',n,'mmp',np.count_nonzero(vals['coverage']),'generic',vals['generic'].sum());return
 path=OUT/'edit_pool.npz';put(path,**vals)
 base={'queries':N,'historical':H,'base_slots':K,'extra_budget':EXTRA,'index':sha(FOLDER/'complete.json'),'evidence':sha(HERE/'chemical18.py')}
 for tag,mask in [('mmp_all',cover>0),('mmp_in_original',(cover>0)&(kind==1)),('mmp_supplement',kind==2),('scaffold_supplement',kind==3),('scaffold_shared',vals['plain']),('framework_shared',vals['generic'])]:
  base[tag]={'pairs':int(mask.sum()),'queries':int(mask.any(1).sum())}
 base['mmp_unbounded_pairs']=len(q);base['mmp_unbounded_queries']=int(np.unique(q).size)
 done('edit_pool',[path],**base)
 log('edit pool ready',path.stat().st_size)
if __name__=='__main__':construct('--smoke'in sys.argv)

