"""Reconstruct a publication-blocked earlier assay and chemistry bank."""
from paths18 import *
from metric_light18 import LATE
DAYS=['2010_01','2012_01','2014_01','2015_12','2017_12','2019_11','2021_04']
BATCH=DAYS+list(LATE)
PRIVATE=R if LOCAL else R/'workstation'
PINS=load(Path(__file__).with_name('linked_sources18.json'))
DIRECT='registry/dates_plus/'
HOME='publication/results/horizon/'
N=20429
STUDY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
FIVE='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
TAGS=('conn','neutral','scaffold','hfp')
def file(key):
 root=I if key in ('evaluation/donor_keys.npz','registry/full/axis.npz')else PRIVATE
 p=root/key
 assert p.exists() and sha(p)==PINS[key],key
 return p
def reference(k,*col):return read(file(DIRECT+k+'.npz'),*col)
def foundation(k,*col):return read(file(HOME+k+'.npz'),*col)
def vector32(x):
 return np.fromiter((bytes.fromhex(t.decode())if t else bytes(32)for t in x),dtype='V32',count=len(x))
def snapshots(name,with_features=False):
 # The forward branch opens only structures, identity fields and the
 # archived direct nominations. No future outcome is needed by search.
 if name in DAYS:
  z=foundation(name+'/episodes','queries','papers','first')
  assert z['first'].min()>int(name[:4])
  p=B/'study.npz';assert sha(p)==STUDY
  ids=read(p,'ids')['ids'][z['queries']]
  keys=read(file('evaluation/donor_keys.npz'),*TAGS)
  keys={k:a[ids]for k,a in keys.items()}
  f=D/'prints.npy';assert sha(f)==FIVE
  fp=np.load(f,mmap_mode='r',allow_pickle=False)[z['queries']]
  header=z['papers'][:,1]
  pub=np.unique(header[header<1000000])
  doc=read(file('evaluation/docs_C.npz'),'doc')['doc'][pub]
  cutoff=int(name[:4]);origin=z['queries'];path=name+'/molecular'
 else:
  f=I/'evaluation'/(name+'.npz');assert sha(f)==LATE[name]
  fields=read(f,'five',*TAGS);fp=fields.pop('five')
  keys={k:x.astype('S64'if k in ('scaffold','hfp')else'S14')for k,x in fields.items()}
  origin=np.arange(len(fp));doc=np.array([],dtype='i4')
  cutoff=2023;path='2023_05/'+name
 fields=['origin','ids']+(['x','cols']if with_features else [])
 native=foundation(path,*fields)
 assert np.array_equal(native['origin'],origin) and native['ids'].shape==(len(fp),64)
 assert fp.shape==(len(origin),5,256)and fp.dtype==np.uint8
 return fp,keys,doc,cutoff,native
def restrict(k,doc,year):
 bank=load(file(DIRECT+'bank.json'))
 assert bank['axis']==str(read(file('registry/full/axis.npz'),'axis_sha256')['axis_sha256'])
 chem=reference('chemistry')
 hits=reference('association')
 eligible=reference('eligible','doc','q')
 offers=reference('event_map','pair')
 signs=reference('supplement')
 keep=hits['stable_sign']|((hits['n_signed']==0)&~hits['cp_pair']&~hits['within_alias_conflict'])
 assert np.array_equal(np.flatnonzero(hits['stable_sign']),signs['pair'])
 assert not (keep&(hits['conflict']|hits['cp_pair'])).any()
 for name in ('q','t','y','doc','year','ep'):
  assert np.array_equal(hits[name][hits['stable_sign']],signs[name])
 assert np.array_equal(hits['y'][keep]>=0,hits['stable_sign'][keep])
 # Whole dates apply before the publication and chemistry gates.
 before=keep&(hits['year']<=year)
 known_doc=offers['pair']>=0
 papers=np.zeros(len(keep),bool)
 papers[offers['pair'][known_doc&np.isin(eligible['doc'],doc)]]=True
 forms=np.concatenate([k['conn'],k['neutral']]);forms=np.unique(forms[forms!=b''])
 q=hits['q']
 identity=np.isin(chem['raw'],forms)|np.isin(chem['neutral'],forms)
 radius=np.isin(chem['r2'],vector32(k['hfp']))
 expected=reference('expected')
 assert np.array_equal(expected['r2'][chem['roster']],chem['r2'])
 sc=expected['sc'][chem['roster']]
 sub=vector32(k['scaffold'][k['scaffold']!=b''])
 shared=np.isin(sc,sub)
 conflict=identity|radius|shared
 valid=before&~papers&~conflict[q]
 ix=np.flatnonzero(valid)
 assert not conflict[q[ix]].any() and not papers[ix].any()
 if year==2023:assert valid.sum()==before.sum()
 lig,idx=np.unique(q[ix],return_inverse=True);idx=idx.ravel()
 rec,place=np.unique(hits['t'][ix],return_inverse=True);place=place.ravel()
 # Contradictory source records never receive a majority sign.
 status=hits['y'][ix].astype('i4')
 assert np.all(np.isin(status,[-1,0,1]))and len(rec)>48
 assert np.all(hits['year'][ix]<=year)
 assert np.array_equal(np.unique(idx),np.arange(len(lig)))
 source=hits['source'][ix]
 payload=dict(q=idx.astype('i4'),t=place.astype('i4'),sign=status,ep=hits['ep'][ix].astype('i4'),
  exact=(hits['n_exact'][ix]>0).astype('i4'),binding=(hits['n_binding'][ix]>0).astype('i4'),
  age=(year-hits['year'][ix]).astype('i4'),lig=lig,rec=rec,source=source,proof=bank['accepted'])
 counts=dict(year=year,eligible=int(keep.sum()),prior=int(before.sum()),paper=int((before&papers).sum()),
  identity=int((before&identity[q]).sum()),fingerprint=int((before&radius[q]).sum()),
  scaffold=int((before&shared[q]).sum()),accepted=int(valid.sum()),receptors=len(rec),molecules=len(lig),
  active=int((status==1).sum()),weak=int((status==0).sum()),unspecified=int((status<0).sum()))
 return payload,counts
def load_references(data):
 f=O/'dates_plus/accepted.npy'
 assert sha(f)==data['proof']
 x=np.load(f,allow_pickle=False,mmap_mode='r')
 assert x.dtype==np.uint8 and x.shape[1:]==(5,256)
 return x[data['lig']]
if __name__=='__main__':
 for k in BATCH:
  q,keys,doc,year,t=snapshots(k)
  r,count=restrict(keys,doc,year);stamp(k,len(q),count)
