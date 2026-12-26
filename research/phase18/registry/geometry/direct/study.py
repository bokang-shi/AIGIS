"""Strict dated historical ingredients. Never condition a fit on development results."""
import sys,os,gc,time,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.setdefault('AIGIS_X18_SCOPE','publication')
sys.path.insert(0,os.environ.get('AIGIS_X18_ENGINE',str(HERE.parents[2]/'engine')))
from episodic18 import selected,identity
from panel18 import A,B,D,R,I,LOCAL,SCOPE,axis,read,sha,load,write,table,stamp,tmp,np,groupcheck
import torch
assert SCOPE=='publication'
DIR=A/'geometry/direct'if LOCAL else R/'workstation/registry/geometry/direct'
ARCHIVE=DIR/'runs'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
SAFE='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
F=A/'full';Q=I/'evaluation'
INTERVAL=Q/'assay_intervals.npz';CUT=Q/'publication_guard18.npz';WHOLE=F/'esm.npy';CAV=F/'esm_cavity.npy';NULL=F/'esm_cavity_control.npy';GEO=I/'structure/cavity.npz';MOL=D/'molecule.npy';PA=DIR/'physical_training.npz'
FITS=('common','prot0','family1')
assert str(axis()['axis_sha256'])==AXIS and sha(CUT)==SAFE
def checked(p,name):
 assert sha(p)==load(DIR/(name+'.json'))['outputs']['registry/geometry/direct/'+p.name]['sha256']
def vector_hash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def tissue(fit):
 assert fit in FITS
 tests=selected(fit);p=tests[0]
 assert all(v['registration_guard']==SAFE and identity(v)==identity(p)for v in tests)
 path=DIR/(fit+'_teacher.npz');checked(path,fit+'_teacher');checked(PA,'physical')
 t=read(path);assert str(t['axis_sha256'])==AXIS and str(t['guard'])==SAFE and str(t['bank'])==fit
 c=read(CUT,'conservative_veto_chem17','conservative_keep17')
 eligible=p['tr'][c['conservative_veto_chem17'][p['tr']]]
 np.testing.assert_array_equal(eligible,t['training'])
 meta=read(INTERVAL,'row17','dated','year','train_'+fit,'study_sha256','i','t','doc','lig','y','direction','bound','ep','assay_group','matched_panel')
 assert str(meta['study_sha256'])==sha(B/'study.npz')
 pick=meta['train_'+fit]&meta['dated']&np.isin(meta['row17'],eligible)
 ix=np.flatnonzero(pick)
 np.testing.assert_array_equal(ix,t['interval_rows'])
 assert np.all((meta['year'][ix]>=1900)&(meta['year'][ix]<=2023))
 s=read(B/'study.npz','t','i','doc','y','lig','ids')
 for k in ('t','i','doc','lig','y'):np.testing.assert_array_equal(meta[k][ix],s[k][meta['row17'][ix]])
 assert np.all(c['conservative_keep17'][meta['row17'][ix]])
 rows=axis()['legacy_to_row'][meta['t'][ix]];donors,d=np.unique(rows,return_inverse=True);d=d.ravel()
 assert np.all(rows>=0)and np.isin(donors,p['target']).all()
 for v in tests:
  assert not np.intersect1d(axis()['seq_group'][v['hold']],axis()['seq_group'][donors]).size
  assert np.all(np.isin(v['target'],p['target']))
 lig,x=np.unique(meta['i'][ix],return_inverse=True);x=x.ravel()
 u=read(PA,'features','valid','names','ids','allowed_'+fit,'guard')
 assert str(u['guard'])==SAFE and np.array_equal(u['ids'],s['ids'])
 assert u['allowed_'+fit][lig].all()and u['valid'][lig].all()
 physical=u['features'][lig].copy()
 molecule=np.load(MOL,mmap_mode='r')[lig].copy()
 assert np.isfinite(molecule).all()and np.isfinite(physical).all()
 ct=np.concatenate([physical,molecule],axis=1);del physical,molecule,u
 mu=ct.mean(0,dtype='d').astype('f');std=ct.std(0,dtype='d').clip(1.e-4).astype('f')
 feat=np.clip((ct-mu)/std,-6,6);del ct
 xv=np.searchsorted(lig,t['i17']);rv=np.searchsorted(donors,t['row'])
 assert np.array_equal(lig[xv],t['i17'])and np.array_equal(donors[rv],t['row'])
 keys=rows.astype('i8')*1000000+meta['i'][ix]
 assert np.isin(t['row'].astype('i8')*1000000+t['i17'],keys).all()
 region=t['contacts'].astype('f');usable=region.sum(1)>0
 teacher=np.column_stack([xv,rv])[usable]
 contact=region[usable]/region[usable].sum(1,keepdims=True)
 assert np.all(np.isin(t['events'][:,1],meta['row17'][ix]))
 ep=meta['ep'][ix];y=meta['y'][ix].astype('f');bound=meta['bound'][ix];direct=meta['direction'][ix]
 assert np.isfinite(bound).all()and np.all((ep>=0)&(ep<3))
 assert np.all(((bound-6.)*(2*y-1))>=-1.e-5)
 def pairs(key,side,seed):
  group=meta[key][ix];rng=np.random.default_rng(seed)
  pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
  up,u=np.unique(group[pos],return_inverse=True);dn,v=np.unique(group[neg],return_inverse=True)
  live=np.intersect1d(up,dn);g1=pos[np.argsort(group[pos],kind='stable')];g0=neg[np.argsort(group[neg],kind='stable')]
  def draw(idx):
   begin=np.searchsorted(group[idx],live);end=np.searchsorted(group[idx],live,side='right')
   return idx[begin[:,None]+(rng.random((len(begin),5))*(end-begin)[:,None]).astype('i4')]
  i,j=draw(g1),draw(g0);ok=side[i]!=side[j];a=np.column_stack((i[ok],j[ok])).astype('i4')
  assert len(a)>100 and (group[a[:,0]]==group[a[:,1]]).all()
  assert (ep[a[:,0]]==ep[a[:,1]]).all()
  return np.unique(a,axis=0)
 select=pairs('matched_panel',d,83141);assay=pairs('assay_group',x,83271)
 assert np.all(x[select[:,0]]==x[select[:,1]])and np.all(d[assay[:,0]]==d[assay[:,1]])
 assert np.all(meta['doc'][ix][select[:,0]]==meta['doc'][ix][select[:,1]])
 assert not np.intersect1d(meta['doc'][ix],read(CUT,'doc_index')['doc_index']).size
 stats=dict(fit=fit,bank=identity(p),axis=AXIS,guard=SAFE,n=len(y),n_ligands=len(lig),n_donors=len(donors),
    direct_count=len(np.unique(p['target'])),assay_pairs=len(assay),molecule_pairs=len(select),teachers=len(teacher),teacher_proteins=len(np.unique(teacher[:,1])),
    sites=len(t['row']),dated_minimum=int(meta['year'][ix].min()),dated_maximum=int(meta['year'][ix].max()),
    rows=vector_hash(ix),teachers_hash=sha(path),intervals=sha(INTERVAL),physical=sha(PA),molecular=sha(MOL),positive=int(y.sum()),weak=int(len(y)-y.sum()),boundaries=int((direct!=0).sum()))
 data=dict(x=x,d=d,y=y,ep=ep,bound=bound-6.,direct=direct,select=select,assay=assay,teacher=teacher,contact=contact,chemical=feat)
 return dict(stats=stats,panels=tests,data=data,mu=mu,std=std,donors=donors,posterior=t['posterior'],lig=lig,site_mask=t['valid'],allowed=eligible)
def queries(p,mu,std):
 if p['name']in FITS:
  x=read(PA,'features','valid','query_'+p['name']);q=p['ix']
  assert np.array_equal(q,x['query_'+p['name']])and x['valid'][q].all()
  data=np.column_stack((x['features'][q],np.load(MOL,mmap_mode='r')[q]));sources=[PA,MOL]
 else:
  n=p['name'];phys=DIR/('physical_'+n+'.npz');chem=Q/(n+'_features.npz')
  checked(phys,'physical');x=read(phys);v=read(chem,'panel_sha256','molecule','valid')
  assert str(v['panel_sha256'])==sha(Q/(n+'.npz'))and v['valid'][p['query_origin']].all()
  assert x['valid'].all()and np.array_equal(x['origin'],p['query_origin'])
  assert vector_hash(p['packed'])==str(x['packed_sha'])and str(x['guard'])==SAFE
  data=np.column_stack((x['features'],v['molecule'][p['query_origin']]));sources=[phys,chem]
 assert np.isfinite(data).all()and len(data)==len(p['ix'])
 return np.clip((data-mu)/std,-6.,6.).astype('f'),[sha(q)for q in sources]
def feature_map():
 # Fixed physicochemical families of residues. Global ESM remains a separate control.
 aa='ACDEFGHIKLMNPQRSTVWYUX'
 classes=['AVILM','FWY','WYH','KR','DE','H','NQST','CUM','DEHNQRSTY','GPA','ST','FIVLWY']
 return np.asarray([[x in g for g in classes]for x in aa],'f')
def receptors(store,mode):
 g=read(GEO,'features','acc','axis_sha256','mask')
 assert np.array_equal(g['acc'],axis()['acc'])and str(g['axis_sha256'])==AXIS
 good=g['mask'];assert np.array_equal(good,store['site_mask'])
 shape=g['features'].astype('f')
 freq=shape[:,:,:88].reshape(-1,4,4,22)**2
 chem=(freq@feature_map()).reshape(len(good),4,-1)
 physical=np.concatenate((shape,chem),axis=2)
 d=store['donors'];context=np.load(NULL if mode=='random'else CAV,mmap_mode='r')
 globe=np.load(WHOLE,mmap_mode='r')[:,2];size=len(globe)
 def scale(x):
  return x.mean(0,dtype='d').astype('f'),x.std(0,dtype='d').astype('f').clip(.0002)
 def tr(x,n):return np.clip((x-n[0])/n[1],-6,6)
 norm=scale(globe[d].astype('f'));idx=d[:,None];valid=good[d]
 loc=(context[d].astype('f')-globe[d,None].astype('f'))[valid]
 slot=scale(loc);ph=scale(physical[d][valid]);del loc
 whole=np.empty((size,1280),'f2')
 reg=np.empty((size,4,1280+physical.shape[-1]),'f2')
 for j in range(0,size,192):
  sl=slice(j,j+192);glob=globe[sl].astype('f')
  whole[sl]=tr(glob,norm);features=context[sl].astype('f')-glob[:,None]
  reg[sl,:,:1280]=tr(features,slot);reg[sl,:,1280:]=tr(physical[sl],ph)
  reg[sl][~good[sl]]=0.
 posterior=store['posterior'].copy()
 if mode in ('uniform','global','random','shape_uniform'):
  posterior=good/good.sum(1,keepdims=True).clip(1)
 if mode=='permuted':
  rng=np.random.default_rng(42187)
  for i in range(len(good)):
   live=np.flatnonzero(good[i])
   if len(live)>1:posterior[i,live]=np.roll(posterior[i,live],rng.integers(1,len(live)))
 # No location bias for a missing pocket or one valid region.
 assert np.allclose(posterior.sum(1),good.any(1),atol=2.e-6)
 return dict(whole=whole,reg=reg,good=good,prior=posterior.astype('f')),dict(norm=norm,slot=slot,shape=ph)

