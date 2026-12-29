"""Historical paired panel source for the original fixed benchmark.

The unit is an actual ligand assayed on two targets in one document
under one stored, coarsened endpoint. No observation is created by merging
ligands. Query and held response data do not enter this module.
"""
from pathlib import Path
import sys
ZONE=Path(__file__).resolve().parent
sys.path.insert(0,str(ZONE.parent))
from prefix_wire18 import *
from winner_axis18 import references
import bench
LOG=ZONE/'evidence'; LOG.mkdir(exist_ok=True)
DEST=B/'beyond'; DEST.mkdir(exist_ok=True)
bench.REPORT=LOG
EVENT_PACKET=DEST/'exposures.npz'; BOOK=LOG/'sources.json'
ABSTAIN=B/'assay/scores.npz'
VETO='9e6dc233fa2061ef89379ba86cd7a06a44fab36909769252b617ba2e82141eb2'
FP=R16/'molecular/packed.npy'
FP_SHA='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
FROZEN=.7577923104863856
H=658360
def host(limit=1.11):
 gc.collect()
 r=psutil.Process().memory_info()
 memory=max(r.rss,getattr(r,'peak_wset',0))/2**30
 free=psutil.virtual_memory().available/2**30
 if memory>limit or free<1.86:raise MemoryError(f'{memory:.3f} GiB used and {free:.3f} GiB available')
 return round(memory,3)
def nbytes():return sum(p.stat().st_size for p in DEST.rglob('*')if p.is_file())
def checked(path,pin):
 assert sha(path)==pin,path
 return path
def scorecards(stem,paths,**details):
 done(stem,paths,op=sha(Path(__file__)),source=sha(ZONE/'sources.py'),peak=host(),private_bytes=nbytes(),**details)
 assert nbytes()<=96500000
def classes(w):
 # Do not group molecules lacking a scaffold by their generic null value.
 available=w['scaffold_available'];scaf=w['scaffold_group'];alias=w['identity_group']
 return np.where(available,scaf,scaf.max()+1+alias).astype('i4')
def records():
 h=read(checkfile(EVENTS),'assay_t','assay_lig','assay_source','assay_doc','assay_e','assay_y','assay_px','assay_year','eligible')
 w=read(checkfile(WIDE),'temporal_keep','broad_index','identity_group','scaffold_group','scaffold_available')
 assert np.array_equal(h['eligible'],read(checkfile(RAW),'eligible')['eligible'])
 use=w['temporal_keep'] & h['eligible'][h['assay_t']]
 assert use.sum()==835271
 x={name[6:]:v[use]for name,v in h.items()if name.startswith('assay_')}
 assert np.all((x['year']>=1900)&(x['year']<=2023))
 assert np.isin(x['source'],[0,1]).all()and np.isin(x['e'],[0,1]).all()and np.isin(x['y'],[0,1]).all()
 assert np.array_equal(x['doc']>=19053,x['source']>0)
 assert x['doc'].max()<32767 and x['t'].max()<TGT and x['lig'].max()<H and x['lig'].min()>=0
 p=np.isfinite(x['px'])
 assert np.array_equal(x['px'][p]>=6.,x['y'][p]>0)
 idx=np.searchsorted(w['broad_index'],x['lig']);assert np.array_equal(w['broad_index'][idx],x['lig'])
 x['alias']=w['identity_group'][idx]
 x['scaf']=classes(w)[idx]
 x['study']=2*x['doc']+x['e']
 # Force multiplication itself into 64 bits even under legacy promotion.
 key=x['study'].astype('i8')*H+x['lig']
 order=np.lexsort((x['t'],key))
 xx={name:v[order]for name,v in x.items()};key=key[order]
 assert np.all((np.diff(key)>0)|(np.diff(xx['t'])>0))
 start=np.r_[0,np.flatnonzero(np.diff(key))+1];size=np.diff(np.r_[start,len(key)])
 return xx,start,size
def panel_pairs(x,start,size,max_width=32):
 ix=np.flatnonzero((size>=2)&(size<=max_width))
 n=size[ix];tot=int((n*(n-1)//2).sum())
 a=np.empty(tot,'i4');b=np.empty_like(a);m=np.empty(tot,'i2')
 at=0
 for lim in np.unique(n):
  bins=ix[n==lim]
  i,j=np.triu_indices(lim,1)
  end=at+len(i)*len(bins);block=slice(at,end)
  a[block]=(start[bins,None]+i[None,:]).ravel()
  b[block]=(start[bins,None]+j[None,:]).ravel()
  m[block]=lim
  at=end
 assert at==tot
 assert np.array_equal(x['alias'][a],x['alias'][b])and np.array_equal(x['study'][a],x['study'][b])
 assert np.array_equal(x['lig'][a],x['lig'][b])and np.array_equal(x['year'][a],x['year'][b])
 assert np.all(x['t'][a]<x['t'][b])
 pair=x['t'][a]*TGT+x['t'][b];doc=x['study'][a];same=x['alias'][a]
 sign=(2*x['y'][a]+x['y'][b]).astype('i1')
 exact=np.isfinite(x['px'][a])&np.isfinite(x['px'][b])
 # Collapse repeated spellings independently for an observed pair. Events
 # conflicting for either receptor in that role are excluded, not averaged.
 s=np.lexsort((x['lig'][a],~exact,same,doc,pair))
 ptr=np.r_[0,np.where((np.diff(pair[s])!=0)|(np.diff(doc[s])!=0)|(np.diff(same[s])!=0))[0]+1]
 agree=np.minimum.reduceat(sign[s],ptr)==np.maximum.reduceat(sign[s],ptr)
 q=s[ptr[agree]]
 d={'pair':pair[q].astype('i4'),'study':doc[q].astype('i4'),'lig':x['lig'][a[q]],'alias':same[q],
    'scaf':x['scaf'][a[q]],'width':m[q],'sign':sign[q],'exact':exact[q],
    'delta':np.where(exact[q],x['px'][a[q]]-x['px'][b[q]],0.).astype('f'),
    'pivot':np.where(exact[q],(x['px'][a[q]]+x['px'][b[q]])/2.-6.,0.).astype('f')}
 assert np.isfinite(d['delta']).all()
 direction=(d['sign']//2-d['sign']%2)
 assert (direction[d['exact']]*d['delta'][d['exact']]>=0.).all()
 info=dict(eligible_measurements=len(x['t']),same_ligand_cells=len(start),multiple=len(ix),
   all_described_pairs=int((size*(size-1)//2).sum()),wide_panels=int((size>max_width).sum()),max_width=max_width,
   measured_pairs=tot,duplicates=tot-len(ptr),contradictions=int((~agree).sum()),retained=len(q),
   exact_count=int(d['exact'].sum()),ligands=np.unique(d['lig']).size,identities=np.unique(d['alias']).size,
   documents=np.unique(d['study']//2).size,discordant=(direction!=0).sum())
 return d,info
def classes2(d):
 p=d['pair'];s=d['study'];sign=d['sign'];y=sign//2-sign%2
 ptr=np.r_[0,np.flatnonzero((np.diff(p)!=0)|(np.diff(s)!=0))+1]
 n=np.diff(np.r_[ptr,len(p)]).astype('i4')
 row=p[ptr];study=s[ptr]
 rev=(np.minimum.reduceat(y,ptr)<0)&(np.maximum.reduceat(y,ptr)>0)
 varied=np.minimum.reduceat(y,ptr)!=np.maximum.reduceat(y,ptr)
 disagree=np.maximum.reduceat(np.abs(y),ptr)>0
 u=np.r_[0,np.flatnonzero(np.diff(row))+1]
 k=np.diff(np.r_[u,len(row)]).astype('i4')
 summ={name:np.add.reduceat(mask.astype('i4'),u)for name,mask in (
  ('reversing',rev),('responsive',varied),('discordant',disagree),('dose',np.add.reduceat(d['exact'].astype('i4'),ptr)>=2))}
 full=ptr[u]
 v=dict(pair=row[u],start=full,experiments=k,observations=np.add.reduceat(n,u),**summ,
   multiple_sides=(np.minimum.reduceat(y,full)<0)&(np.maximum.reduceat(y,full)>0))
 keys=dict(pairs=len(u),experiments=len(n),reversible_experiments=rev.sum(),varying_experiments=varied.sum(),
           multiple_sides=v['multiple_sides'].sum(),reversible_pairs=(v['reversing']>0).sum(),
           varying_pairs=(v['responsive']>0).sum(),discordant_pairs=(v['discordant']>0).sum(),multi_experiment=(k>1).sum())
 return v,keys
def verify():
 note=json.loads(BOOK.read_text())
 assert note['source']==sha(Path(__file__))and note['files'][EVENT_PACKET.name]==sha(EVENT_PACKET)
 d=read(EVENT_PACKET);v,counts=classes2(d)
 assert note['statistics']==counts
 return d,v
def main():
 x,i,n=records();d,count=panel_pairs(x,i,n)
 del x;gc.collect();v,keys=classes2(d)
 print(count,keys,flush=True)
 assert not EVENT_PACKET.exists()
 compressed(EVENT_PACKET,**d)
 scorecards('sources',[EVENT_PACKET],evidence=count,statistics=keys,inputs={p.name:sha(p)for p in (EVENTS,WIDE,RAW)},
    controls='One actual ligand in a dated study with the same endpoint class. Ambiguous alias signs omitted. No outcome for unreported pairs.')
 verify()
if __name__=='__main__':main()
