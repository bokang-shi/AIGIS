"""Eight mutually exclusive pre-2024 teacher holdouts for Joint Prediction.

Do not run without the vetted publication receipt and immutable inputs. Fold
views share no paper, scaffold, exact fingerprint or parent with their own
learned gallery. Every donor voting for a training candidate comes from the
same held fold. Neither relationship IDs nor medical measurements are exposed
to the prediction-only feature generator.
"""
from pathlib import Path
import argparse,os,json,time,hashlib,gc
import numpy as np
import joint_panel_evidence18 as ep
from joint_broad_identity18 import canonical
from joint_broad_worker18 import search
HERE=Path(__file__).resolve().parent
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
STUDY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
DATA='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
REFERENCE='5652e48ba6cd87047bf4e4f02370447c325e4c73e22c8384ce07214e444775ff'
ORD='e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'
PART='edc0139184e9fb63d5fe1adc2566b4d2897b7031c2903ee6d0216889ff5e801d'
FP='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
MODE='coupled_aligned_tail'
SPEC=HERE/'joint_panel_assets.json'
DEV=('offaxis','supported_late')
def read(f,*names):
 with np.load(f,allow_pickle=False)as data:return {k:data[k]for k in (names or data.files)}
def jsonread(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def write(p,v=None,**data):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.part.'+str(os.getpid()))
 if v is not None:tmp.write_text(json.dumps(v,sort_keys=True,ensure_ascii=True,allow_nan=False,indent=1)+'\n',encoding='utf8',newline='\n')
 else:
  with tmp.open('wb')as f:np.savez_compressed(f,**data)
 tmp.replace(p)
def inputs(local=False):
 root=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25' if local else Path(os.environ['RUN'])
 w=root if local else root/'workstation'
 i=root if local else root/'inputs'
 seventeen=root.parent/'phase17_2026-12-20/protein' if local else Path(os.environ['BIO'])/'inputs'
 d=dict(reference=w/'publication/results/episodes/donors/reference.npz',partition=w/'publication/results/offer/partition.npz',
    history=w/'registry/date/deploy/common_training.npz',guard=i/'evaluation/publication_guard18.npz',
    axis=i/'registry/full/axis.npz',study=seventeen/'study.npz',
    prints=seventeen/'prints.npy' if local else i/'training/prints.npy')
 for name in tuple('training_'+str(i)for i in range(8))+tuple(k+'_8'for k in DEV):
  d[name]=w/'publication/results/offer/slates'/MODE/(name+'.npz')
 for name in DEV:d['horizon_'+name]=w/f'publication/results/horizon/aggregate_{name}.npz'
 d['peers']=(root/'remote'if local else root)/'publication/results/broad_joint/peers.npz'
 for tag in ('chemistry','registration'):d[tag]=w/f'evaluation/broad_joint/{tag}.npz'
 return d
def directory():
 return Path(os.environ['RUN'])/'publication/results/library_response'
def bindings():
 candidates=inputs(True)
 pins=dict(guard=GUARD,history=DATA,axis=ORD,study=STUDY,reference=REFERENCE,partition=PART,prints=FP)
 p=candidates['partition'].parents[2]
 extra={}
 for label in ('chemistry','registration','peers'):
  pins[label]=sha(candidates[label])
 for k,f in candidates.items():
  if k in pins:continue
  tag='horizon_mix_'+k[8:]if k.startswith('horizon_')else'offer_slate_'+MODE+'_'+k
  note=p/'journal'/(tag+'.json')
  ref=jsonread(note)
  files={key.replace(chr(92),'/'):v for key,v in ref['files'].items()}
  if k.startswith('training_')or k.endswith('_8'):assert ref['partition']==PART
  pins[k]=files[f.relative_to(p.parent).as_posix()]
  extra[tag]=sha(note)
 assert set(candidates)==set(pins)
 for k,h in pins.items():assert sha(candidates[k])==h,k
 assert pins['peers']=='c096c8350dffdb1a0ce838abcc3dcd98ea6e7c25a551c06af570fe4cd341693c'
 spec=dict(axis=AXIS,publication=GUARD,history=pins,receipts=extra,folds=8,
    timestamp='2026-12-26',labels='observed active, measured weak, unreported retrieval distractor',
    task='Historical holdouts for a supplied-library direct ranking strategy',
    code={k:sha(HERE/k)for k in ('joint_broad_peers.cpp','joint_broad_worker18.py','joint_broad_identity18.py',
                                      'joint_panel_bank18.py','joint_panel_evidence18.py')})
 if SPEC.exists():assert jsonread(SPEC)==spec
 else:write(SPEC,spec)
 print('verified',len(pins),sha(SPEC))
def custody(names,local=False):
 f=inputs(local);auth=jsonread(SPEC)
 assert auth['axis']==AXIS and auth['publication']==GUARD
 for k,v in auth['code'].items():
  assert sha(HERE/k)==v,k
 for k in names:assert sha(f[k])==auth['history'][k],k
 return f
def offer(p):
 z=read(p);assert tuple(z['columns'])==ep.LABELS and z['ids'].shape==(len(z['origin']),112)
 return z
def source(f,fold):
 ref=read(f['reference'])
 parts=read(f['partition'])
 assert str(parts['reference'])==REFERENCE
 assert np.array_equal(ref['origin'],parts['origin'])and len(parts['origin'])==213310
 r=parts['origin'];which=np.flatnonzero(parts['fold']==fold)
 selected=r[which];keep=parts['allowed'][fold]
 assert not keep[selected].any()and keep.dtype==np.bool_
 # Construct all exclusions independently rather than trusting the stored bit.
 e=ref['edges'];assert np.all(np.bincount(e[:,0],minlength=len(keep))[r]==1)
 documents=ref['doc'][selected]
 forbidden=np.zeros(len(keep),bool)
 forbidden[e[np.isin(e[:,1],documents),0]]=True
 for label in ('scaffold','hfp'):forbidden|=np.isin(ref[label],ref[label][selected])
 aliases=np.r_[ref['neutral'][selected],ref['conn'][selected]]
 forbidden|=np.isin(ref['neutral'],aliases)|np.isin(ref['conn'],aliases)
 assert np.array_equal(~forbidden,keep)
 assert not np.intersect1d(documents,ref['doc'][r[parts['fold']!=fold]]).size
 cfg=read(f['history'],'tr','guard')
 assert str(cfg['guard'])==GUARD
 ids=cfg['tr']
 limits=read(f['guard'],'conservative_keep17','conservative_veto_chem17')
 assert limits['conservative_keep17'][ids].all()
 usable=limits['conservative_veto_chem17'][ids]
 assert usable.sum()==328495
 study=read(f['study'],'i','doc','t','y')
 index=ref['index']
 assert np.array_equal(np.unique(study['i'][ids]),index)
 # Neither of the extra two cross-paper chemistry exclusions occurs in
 # the single-paper historical cohort. Keep them outside calibration.
 assert not np.isin(index[r],study['i'][ids[~usable]]).any()
 ids=ids[usable]
 m=read(f['axis'],'axis_sha256','legacy_to_row');assert str(m['axis_sha256'])==AXIS
 labels=m['legacy_to_row'][study['t'][ids]]
 assert labels.min()>=0
 ref_id=index[selected]
 look=np.full(int(index.max())+1,-1,'i4');look[ref_id]=np.arange(len(ref_id))
 q=look[study['i'][ids]];ok=q>=0
 assert np.array_equal(documents[q[ok]],study['doc'][ids[ok]])
 pair=q[ok].astype('i8')*ep.N+labels[ok]
 choice=study['y'][ids[ok]]
 assert np.isin(choice,[0,1]).all()
 key,ix=np.unique(pair,return_inverse=True)
 count=np.bincount(ix.ravel());yes=np.bincount(ix.ravel(),weights=choice)
 agree=(yes==count)|(yes==0)
 table=offer(f['training_'+str(fold)])
 assert np.array_equal(table['origin'],selected)and np.array_equal(table['index'],which)
 ids=table['ids']
 code=np.arange(len(ids),dtype='i8')[:,None]*ep.N+ids
 key=key[agree];values=(yes[agree]>0).astype('i1')
 pos=np.searchsorted(key,code).clip(max=len(key)-1)
 y=np.where(key[pos]==code,values[pos],-1).astype('i1')
 fingerprints=np.load(f['prints'],mmap_mode='r',allow_pickle=False)
 # Shared numeric alias codes are zero-padded only to reuse the live
 # matching routine. Zero carries no special meaning in this encoding.
 names=[np.char.zfill(ref[k][selected].astype('U14'),14) for k in ('conn','neutral')]
 meta=dict(allowed=int(keep.sum()),reports=len(np.unique(documents)),rows=len(selected),
           measured=int(len(key)),discordant=int((~agree).sum()),active=int(values.sum()),weak=int((values==0).sum()),
           active_in_bank=int((y==1).sum()),weak_in_bank=int((y==0).sum()))
 return table,fingerprints[ref_id],names,y,meta
def neighbourhood(fp,names,threads):
 index,cluster,_=canonical(fp,*names)
 info=np.zeros((len(fp),8),'i4');info[:,0]=cluster
 structure=dict(bits=fp[:,0],info=info,index=index,eligible=np.ones(len(index),'i4'))
 top,sim=search(structure,threads)
 me=np.arange(len(fp))[:,None]
 assert (top[:,0]>=0).all()and not ((top[:,0]==me)|(cluster[top[:,0]]==cluster[:,None])).any()
 return top[:,0],sim[:,0],len(index)
def encode(table,y,fp,keys,threads,smoke):
 if smoke:
  from joint_broad_service18 import search as nearest
  p,z=nearest(fp,*keys);n=len(canonical(fp,*keys)[0])
 else:p,z,n=neighbourhood(fp,keys,threads)
 bank=ep.prepare(table['ids'],table['features'])
 total=len(y);ix=np.arange(total);out=[];measure=[];names=None
 for first in range(0,total,192):
  batch=ix[first:first+192]
  names,x=ep.assemble(bank,batch,p[batch],z[batch])
  selected=ep.choose(names,x)
  out.append(np.take_along_axis(x,selected[:,:,None],axis=1).astype('f2'))
  measure.append(ep.gather(y[batch],selected))
 source=np.concatenate(out)
 if not np.isfinite(source).all():raise ValueError('Nonfinite direct features')
 data=np.concatenate(measure)
 assert data.shape==source.shape[:2]and len(names)==source.shape[-1]
 # Peer-free and library models train on exactly these same proposals.
 return dict(x=source,y=data,columns=np.array(names),origin=table['origin'],peers=p,sim=z,
             total_active=(y==1).sum(1).astype('i2')),dict(unique=n,coverage=int((z[:,0]>.33).sum()),
     peer_mean=float((z>.33).sum(1).mean()),kept_A=int((data==1).sum()),kept_W=int((data==0).sum()))
def produce(fold,threads,smoke=False):
 assert 0<=fold<8 and 1<=threads<=8
 start=time.monotonic()
 f=custody(('reference','partition','history','guard','study','axis','prints','training_'+str(fold)),smoke)
 if not smoke:
  save=directory()/'history'/(str(fold)+'.npz');note=save.with_suffix('.json')
  if note.is_file():
   old=jsonread(note)
   assert old['source']==sha(SPEC)and old['fold']==fold and old['data']==sha(save)
   print('Verified existing',fold,old['data']);return
 table,fp,keys,y,meta=source(f,fold)
 print('assembled',fold,meta,flush=True)
 if smoke:
  n=610
  for k in ('origin','ids','features'):table[k]=table[k][:n]
  fp,keys,y=fp[:n],[v[:n]for v in keys],y[:n]
 arrays,coverage=encode(table,y,fp,keys,threads,smoke)
 stamp0=dict(fold=fold,source=sha(SPEC),registered=meta,pilot=smoke,summary=coverage,
     features=list(arrays['x'].shape),seconds=time.monotonic()-start,
     ids=stamp(arrays['origin']),job=os.environ.get('PBS_JOBID','test'))
 if not smoke:
  write(save,**arrays)
  stamp0.update(bytes=save.stat().st_size,data=sha(save));write(note,stamp0)
 print('Prepared',stamp0,flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run with assertions enabled')
 a=argparse.ArgumentParser()
 a.add_argument('--register',action='store_true');a.add_argument('--smoke',action='store_true')
 a.add_argument('--fold',type=int);a.add_argument('--threads',type=int,default=2)
 cfg=a.parse_args()
 if cfg.register:bindings()
 if cfg.fold is not None:produce(cfg.fold,cfg.threads,cfg.smoke)
