"""Materialize compact fit-only scoring bundles, without held identities or row metadata."""
from core import *
import scipy.sparse as sp
import argparse,torch
F=Z/'full'
O=F/'phase17'
D=O/'deploy'
D.mkdir(exist_ok=True)
S=W.parent.parent/'phase17_2026-12-20/protein'
DISCOVERY=('prot0','family1')
BANK=R17/'molecule.npy'
def library_sha(ids,bank=BANK):
 m=np.load(bank,allow_pickle=False,mmap_mode='r')
 h=hashlib.sha256()
 for i in range(0,len(ids),4096):h.update(m[ids[i:i+4096]].tobytes(order='C'))
 return h.hexdigest()
def commit(name,inputs,w,extra,source=None):
 assert np.isfinite(w['field']).all()and np.isfinite(w['value']).all()and len(w['field'])==len(w['acc'])==20429
 assert np.isin(w['label'],[0,1]).all()
 assert np.all(w['library']>=0) and np.all(np.diff(w['library'])>0)
 assert np.all(w['lig']>=0)and w['lig'].max()<len(w['library'])
 assert np.all(w['target']>=0) and w['target'].max()<len(w['donors'])
 path=D/(name+'.npz')
 npz(path,fit=name,library_sha256=library_sha(w['library']),**w)
 manifest=dict(fit=name,axis_sha256=str(w['axis_sha256']),sha256=sha(path),inputs=files(inputs),code=files([W/'core.py',W/'deploy18.py',*(source or [])]),
               size=path.stat().st_size,observations=len(w['lig']),donors=len(w['donors']),ligands=len(w['library']),**extra)
 dump(path.with_suffix('.json'),manifest)
 print(name,'committed',path.name,manifest['observations'],manifest['donors'],manifest['ligands'],manifest['size'],flush=True)
def historical(name):
 assert name in DISCOVERY
 a=read(F/'axis.npz');u=R17/'ready'/(name+'.npz');v=R17/'ready'/(name+'_local.npz')
 gate=R17/'learned'/name/'vote_rank.pt';r=O/(name+'_receptors.npz')
 validate=json.loads(r.with_suffix('.json').read_bytes())
 for item in [u,v,gate]:assert validate['inputs'][label(item)]['sha256']==sha(item)
 assert validate['outputs'][label(r)]['sha256']==sha(r)
 m,t,e=read(u),read(v),read(r)
 assert str(a['axis_sha256'])==str(e['axis_sha256'])
 for key in (t,e):np.testing.assert_array_equal(m['donors'],key['donors'])
 idx=a['t'].copy();idx[e['rows']]=len(t['metadata'])+np.arange(len(e['rows']))
 assert idx.min()>=0 and len(np.unique(idx))==len(a['acc'])
 k=len(m['donors'])
 p=sp.csr_matrix((t['values'],t['j'],t['indptr']),shape=(len(t['metadata']),k))
 q=sp.csr_matrix((e['value'],e['j'],e['indptr']),shape=(len(e['rows']),k))
 projection=sp.vstack([p,q],format='csr')[idx]
 main={k:v for k,v in m.items()if k.startswith(('m0_','m1_','graph_','language_'))or k=='dose_bias'}
 for key in ('field','conditional','donor_response','group','breadth','metadata'):
  main[key]=np.concatenate([(t if key in t else m)[key],e[key]])[idx]
 for key in ('library','lig','target','label','donors'):main[key]=t[key]
 params=torch.load(gate,map_location='cpu',weights_only=True)
 for key,vv in params.items():main['gate_'+key]=vv.numpy()
 b=R17/(name+'.npz');train=read(b,'tr')['tr'];study=read(R17/'study.npz','ids','i','t','y')
 assert np.array_equal(t['library'][t['lig']],study['i'][train])
 assert np.array_equal(t['donors'][t['target']],study['t'][train])
 assert np.array_equal(t['label'],study['y'][train])
 main.update(encoders=2,axis_sha256=a['axis_sha256'],acc=a['acc'],legacy=a['t'],calibration=e['calibration'],source=(study['ids'][main['library']]>=246571).astype('i1'),
             value=projection.data,j=projection.indices,indptr=projection.indptr)
 extra=dict(family='frozen_phase17',legacy_only_rows=int((a['legacy_to_row'][study['t'][train]]<0).sum()),
  limitation='Historical discovery fits include training-only unreviewed supplements. Do not use for panels with omitted training observations.')
 commit(name,[F/'axis.npz',u,v,r,r.with_suffix('.json'),b,R17/'study.npz',gate],main,extra)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('folds',nargs='+',choices=DISCOVERY)
 for fold in parser.parse_args().folds:historical(fold)

