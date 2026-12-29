"""Retrieve a small signed subset of older development forecasts for approved queries only."""
from pathlib import Path
import hashlib,os,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
H=['d037ad9fed13dfe3a8b29482e7614ce9ea6cef7002b745ab35bc36643109b45e',
   'd04cc8a9e1e85eccbbda319847c83c890c709c9b22adb1b03e22c7d2ec9b6efc',
   '8cc7dda81b471a64580161103e91e829cc877cb07676d1c30f5c86b2bf596907',
   '5fa79ab2898b4cea47f72cac2d596270deed0470024cdadd379dc11c729a9ab6']
ORD='a40c18eddea9ebc2febbabb80e34e0be70a3afe8abbb17d97c2841a961311780'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for a in iter(lambda:f.read(2**22),b''):h.update(a)
 return h.hexdigest()
def sig(x):return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def get(p,h,*keys):
 assert sha(p)==h,p
 with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in keys}
def run(k):
 folder=source/'adapt_A/application/scores'
 p=folder/f'fold{k}.json';assert sha(p)==H[k]
 info=json.loads(p.read_text())
 assert not info['labels_opened'] and info['heads']==['positive','survey','sign','rank']
 z=get(p.with_suffix('.npz'),info['scores'],'eligible','q','logits')
 assert all(sig(v)==info['fields'][key]for key,v in z.items())
 q=z['q'];x=np.searchsorted(book['q'],q)
 eq=np.testing.assert_array_equal
 eq(q,book['q'][x]);eq(z['eligible'],book['eligible'])
 selected=[info['arms'].index(name)for name in controls]
 a=z['logits'];assert len(q)>4500 and a.shape==(len(q),2117,9,4)and a.dtype==np.float16
 b=book['eligible']
 # Keep the supplied original lists, plus the leading alternatives under
 # the same single-molecule model. All rows remain separate at inference.
 out=[]
 for step in range(0,len(q),128):
  section=slice(step,step+128)
  c=a[section,:,selected[0],:].astype('f8');p=expit(c);i=x[section]
  direct=p[:,:,0];report=p[:,:,1];sign=p[:,:,2];product=sign*report
  utility=.5*(direct+product)
  raw=[book[key][i]for key in names]
  more=[b[np.argsort(-s,axis=1,kind='stable')[:,:10]]for s in [direct,report,product]]
  orders=np.concatenate(raw+more,axis=1)
  ix=np.searchsorted(b,orders)
  eq(b[ix],orders)
  features=a[section][np.arange(len(i))[:,None],ix][:,:,selected]
  out.append((orders.astype('i2'),features))
 ids,w=[np.concatenate(chunk)for chunk in zip(*out)]
 assert np.isfinite(w).all()
 print('member',k,ids.shape,w.shape)
 return q,ids,w
if __name__=='__main__':
 source=Path(os.environ['XX'])/'results/admission'
 dest=Path(os.environ['XXII'])/'results/ranking/compact'/os.environ['UNIT'];dest.mkdir(parents=True,exist_ok=True)
 names=['incoming','related__late','earlier__raw_rank','earlier__raw_utility','earlier__raw_sign']
 controls=['combined','biological','reassigned','none']
 book=get(source/'changes_A/ranked/orders.npz',ORD,'q','eligible',*names)
 assert len(book['q'])==18323 and 15874 not in book['q']
 with ThreadPoolExecutor(max_workers=2)as pool:cases=list(pool.map(run,range(4)))
 q,u,v=[np.concatenate(a)for a in zip(*cases)]
 order=np.argsort(q);np.testing.assert_array_equal(q[order],book['q'])
 path=dest/'features.npz'
 with path.with_suffix('.tmp').open('wb')as f:
  np.savez_compressed(f,q=q[order],ids=u[order],values=v[order],controls=controls,
    names=names+['additional_direct','additional_report','additional_product'],eligible=book['eligible'])
 path.with_suffix('.tmp').replace(path)
 rec=dict(script=sha(Path(__file__)),input=H,orders=ORD,release=os.environ['REL'],sha=sha(path),bytes=path.stat().st_size)
 (dest/'info.json').write_text(json.dumps(rec,sort_keys=True,indent=1)+'\n')
 print(rec)
