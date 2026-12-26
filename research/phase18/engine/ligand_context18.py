"""Historical assay outcomes, separate from label-free chemical context.

No late, masked-protein or held-family labels are returned by this module.
Contact and ChEBI edges are receptor-side evidence even without an assay.
"""
from atlas18 import *
import torch
from functools import lru_cache
GALLERY='bce231e5f6b31f78205d068ff27f0909abd83a441401339f4daf68e83e78d485'
ASSAY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
BASIS23='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
KEYS23='abdc1b8cc8df3279c381382e66b405ed8314431e90128822511f342918078811'
FPRINT='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
LATEVEC={'offaxis':'f3c64a0ad20fba1acfba035f4da6ec876a818780eb63c991b0ec28aaefd9905f',
 'supported_late':'1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b'}
SOURCE={'assay':ASSAY,'guard':GUARD,'training':BASIS23,'keys':KEYS23,'prints':FPRINT,
 'molecule':PROJ,'roles':ROLE,'contacts':BANK,'qualify':QUALIFIED,'approved':CONFIRM,'gallery':GALLERY}
def signed_array(path,h,keys=None):
 assert sha(path)==h,(path,sha(path))
 if path.suffix=='.npy':return np.load(path,mmap_mode='r',allow_pickle=False)
 return read(path,*(keys or []))
@lru_cache(1)
def history():
 assert SCOPE=='publication'
 s=signed_array(B/'study.npz',ASSAY)
 g=signed_array(PRIVATE/'registry/date/deploy/common_training.npz',BASIS23)
 assert str(g['guard'])==GUARD
 tr=g['tr'];assert len(tr)==328497 and (np.diff(tr)>0).all()
 assert np.array_equal(s['lig'][tr],s['ids'][s['i'][tr]])
 q,ii=np.unique(s['i'][tr],return_inverse=True)
 tt=axis()['legacy_to_row'][s['t'][tr]]
 assert len(q)==238471 and len(np.unique(tt))==1593 and tt.min()>=0
 assert np.array_equal(np.flatnonzero(active_bank()),np.unique(tt))
 ii=ii.ravel().astype('i4')
 a,b,y,conf=unique_pairs(ii,tt,s['y'][tr],20429)
 return dict(index=q,key=s['ids'][q],events=tr,x=ii,target=tt,raw=s['y'][tr],px=s['px'][tr],
      assay=s['e'][tr],doc=s['doc'][tr],q=a,t=b,y=y,conflicts=conf)
def molecules(name):
 if name=='history':
  h=history();i=h['index']
  m=signed_array(D/'molecule.npy',PROJ)
  fp=signed_array(D/'prints.npy',FPRINT)
  key=signed_array(I/'evaluation/donor_keys.npz',KEYS23,['conn','neutral'])
  return dict(five=fp[i],molecule=m[i],**{k:key[k][h['key']].astype('S14')for k in key})
 assert name in DOMAINS
 q=registered(name)
 z=signed_array(I/'evaluation'/(name+'_features.npz'),LATEVEC[name],['molecule','panel_sha256'])
 assert str(z['panel_sha256'])==PANELS_LATE[name][0]and len(z['molecule'])==len(q['five'])
 return dict(five=q['five'],molecule=z['molecule'].astype('f'),
    **{k:q[k].astype('S14')for k in ['conn','neutral']})
def gallery():
 v,origin=confirmed()
 r=signed_array(I/'chemistry/nov2023/participants23.npz',ROLE)
 a=signed_array(PRIVATE/'chemistry/gallery/representations.npz',GALLERY,['molecule','origin'])
 assert np.array_equal(r['acc'],v['acc'])
 # Stable reference row numbers. Distinct biochemical annotations are retained.
 ix,iy=a['origin'].T
 j=np.flatnonzero(ix==1);k=j[np.searchsorted(iy[j],origin)];l=np.flatnonzero(ix==0)
 assert np.array_equal(iy[k],origin)and np.array_equal(iy[l],np.arange(len(r['fp'])))
 fp=np.concatenate([v['fp'],r['fp']]);m=a['molecule'][np.r_[k,l]].astype('f')
 neutral=np.r_[v['neutral'],r['neutral']].astype('S14')
 raw=np.r_[v['original'],r['original']].astype('S14')
 kind=np.r_[np.zeros(len(v['recipient']),'i4'),1+r['kind']]
 recipient=np.r_[v['recipient'],r['recipient']]
 entity=np.r_[v['entity'],len(v['fp'])+r['entity']]
 evidence=np.r_[v['evidence'],np.ones(len(r['entity']))].astype('f')
 order=np.lexsort((entity,kind,recipient));rec,inv=np.unique(recipient[order],return_inverse=True)
 entity=entity[order].astype('i4')
 assert len(rec)==4194 and len(entity)==27388 and len(m)==len(fp)==11329
 assert np.all(np.isfinite(m))and fp.shape==(11329,5,256)
 return dict(fp=fp,molecule=m,neutral=neutral,raw=raw,recipient=rec,group=inv.ravel().astype('i4'),
    entity=entity,kind=kind[order],support=evidence[order],contacts=len(v['fp']))
def chemical_keys(q,g):
 nr=len(g['neutral']);n=len(q['neutral'])
 # Keep both original and neutralised connectivity. A full fingerprint alias
 # has a separate veto because the normalisation maps can differ.
 items=[q['conn'],q['neutral'],g['raw'],g['neutral']]
 assert all(i.dtype.kind=='S'and np.all(np.char.str_len(i)==14)for i in items)
 _,ii=np.unique(np.concatenate(items),return_inverse=True)
 x,y,f,h=np.split(ii.ravel(),[n,n+n,n+n+nr])
 return tuple(u.astype('i4')for u in (x,y,f,h))
if __name__=='__main__':
 g=gallery();h=history()
 stamp(len(h['q']),h['conflicts'],len(g['entity']))
 for name in ('history',)+DOMAINS:
  q=molecules(name)
  a,b,c,d=chemical_keys(q,g)
  stamp(name,len(a),len(c),np.isin(a,c).sum(),np.isin(b,d).sum(),q['molecule'].shape)

