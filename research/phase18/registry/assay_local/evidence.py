"""Training-only masks for within-assay measurement contrasts."""
from pathlib import Path
import sys,os,json,hashlib,shutil
HERE_LOCAL=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE_LOCAL.parent/'hpa'))
from preference import *
WORK=REG/'assay_local'
HPA_RELEASE='d0b6c000b2bed548f804270c6642cc3237cad3d24a4bb08d14a1bd7e8da9566a'
SERIES='9b0519c4fab22aba90633dc68dd826091583a9b2df025d99c33aa5c00667b833'
HISTORY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
PROJ='72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad'
MARKET='cb36202e7120cff2bc50ba8a694a73c8a3e12aea0a532d7f7fbfb4cd1b964fb2'
FITS=('2017_12','2021_04','2023_05')
CAL='2017_12';EARLY='2021_04';FINAL='2023_05'
ARMS=('sure','minimal_first','sure_conditional','minimal_first_conditional')
SCRIPT=HERE_LOCAL/'PLAN.md'
TRACE=E/'assay_training.npz'
def room(added=0):
 used=sum(p.stat().st_size for p in WORK.rglob('*')if p.is_file())
 check(used+added<80*2**20 and shutil.disk_usage(WORK).free-added>4.60*2**30,'quota')
def check_code():
 p=item(pin(H/'DELIVERY.json',HPA_RELEASE))
 for k,z in p['files'].items():
  if k.startswith('code/hpa/'):pin(HERE_HPA/k.split('/')[-1],z['sha256'])
def imports():
 check_code()
 pin(O/'study.npz',HISTORY)
 pin(TRACE,SERIES)
 pin(O/'molecule.npy',PROJ)
 pin(E/'dated17.npz',TIMELINE)
 pin(E/'publication_guard18.npz',GUARD)
 pin(REG/'date/deploy/common_training.npz',TRAIN)
 pin(REG/'full/axis.npz',AXIS_FILE)
 check(len(PROJ)==len(SERIES)==len(HISTORY)==64)
def eligible(q,c):
 # Independent of all outcomes. Both connectivity keys, exact Morgan and scaffold.
 keys=load(pin(E/'donor_keys.npz',KEY_SHA),'conn','neutral','hfp','scaffold')
 indices=historical_ids()[q]
 test={k:v[indices]for k,v in keys.items()}
 return not_seen(test,c.keys)
def not_seen(test,keys):
 valid=np.ones(len(test['conn']),bool)
 for k,x in test.items():
  base=np.r_[keys['conn'],keys['neutral']]if k in ('conn','neutral')else keys[k]
  x=x.astype(base.dtype)
  valid&=(x==b'')|~np.isin(x,base)
 check((test['conn'].astype('S14')!=b'').all()and (test['hfp'].astype('S64')!=b'').all())
 return valid
def allowed(year):
 imports()
 check(year in (2017,2019,2021,2023))
 reg=load(REG/'date/deploy/common_training.npz','tr','guard')
 ix=reg['tr'];check(str(reg['guard'])==GUARD and len(ix)==328497 and (np.diff(ix)>0).all())
 gate=load(E/'publication_guard18.npz','conservative_keep17','conservative_veto_chem17')
 check(gate['conservative_keep17'][ix].all())
 dated_y=load(E/'dated17.npz','study_sha256','study_year')
 check(str(dated_y['study_sha256'])==HISTORY)
 study=load(O/'study.npz','doc','i','t')
 # Calendar before assay class, chemistry veto and missing-assay filters, as in the timeline archive.
 docs=study['doc'];d=docs[ix]
 latest=np.zeros(int(d.max())+1,'i4')
 yr=dated_y['study_year'][ix]
 np.maximum.at(latest,d,yr);check(yr.min()>1900 and latest.max()==2023)
 keep=np.zeros(len(docs),bool)
 keep[ix]=(latest[d]<=year)&gate['conservative_veto_chem17'][ix]
 k=load(TRACE,'doc','i','t','ep','assay','assay_group','row17','year','continuous_ok')
 row=k['row17'];check(row.min()>=0 and row.max()<len(docs))
 for field in ('doc','t','i'):check(np.array_equal(study[field][row],k[field]))
 # The dated horizon rule is applied to all selected documents, including any later raw year.
 update=(np.isin(row,ix)&k['continuous_ok'])
 np.maximum.at(latest,k['doc'][update],k['year'][update])
 ok=keep[row]&k['continuous_ok']&(k['year']<=year)
 ok[ok]&=latest[k['doc'][ok]]<=year
 t=load(REG/'full/axis.npz','legacy_to_row')['legacy_to_row']
 check(t[k['t'][ok]].min()>=0)
 index=np.flatnonzero(ok)
 return {**{g:a[ok]for g,a in k.items()},'t':t[k['t'][ok]],'paper_year':latest[k['doc'][ok]],'index':index}
def cells(c,calibration=False):
 check(c.date in FITS and (not calibration or c.date==CAL))
 upper=2019 if calibration else c.year
 data=allowed(upper)
 if calibration:
  use=data['paper_year']>c.year
  q,back=np.unique(data['i'][use],return_inverse=True);back=back.ravel()
  use[use]=eligible(q,c)[back]
 else:
  use=np.ones(len(data['doc']),bool)
  check(np.isin(data['i'],c.history.donors).all()and not c.history.risk[data['t']].any())
 selected=data['index'][use]
 check(len(selected)>100 and np.all(data['paper_year'][use]<=upper))
 # Only now join prior measured outcomes to the whitelisted event addresses.
 with np.load(TRACE,allow_pickle=False)as h:
  px=h['px'][selected].astype('f')
  y=h['y'][selected].astype('i4')
 check(np.isfinite(px).all()and np.array_equal(px>=6,y))
 t=data['t'][use];q=data['i'][use];doc=data['doc'][use];ep=data['ep'][use];assay=data['assay'][use]
 cell=data['assay_group'][use]
 check(np.all(np.diff(cell)>=0))
 starts=np.flatnonzero(np.r_[True,np.diff(cell)!=0])
 size=np.diff(np.r_[starts,len(q)]);n=np.add.reduceat(y,starts)
 check((np.repeat(doc[starts],size)==doc).all()and (np.repeat(t[starts],size)==t).all())
 check((np.repeat(ep[starts],size)==ep).all()and (np.repeat(assay[starts],size)==assay).all())
 check(not ((np.diff(cell)==0)&(np.diff(q)<=0)).any())
 mixed=(n>0)&(n<size)
 use=np.repeat(mixed,size)
 ids=np.unique(q[use]);pos=np.searchsorted(ids,q[use])
 first=np.cumsum(np.r_[0,size[mixed]])
 check(first[-1]==len(pos))
 receptor=np.unique(t[use]);index=np.searchsorted(receptor,t[use])
 year=data['paper_year'][np.isin(data['index'],selected[use])]
 check(np.issubdtype(cell.dtype,np.integer))
 info=dict(date=c.date,calibration=calibration,raw=len(y),retained=len(index),cells=len(first)-1,
       maximum=int(size[mixed].max()),active=int(y[use].sum()),weak=int((1-y[use]).sum()),
       papers=len(np.unique(doc[use])),receptors=len(receptor),molecules=len(ids),
       exposure=digest(selected[use]),sign=digest(y[use]),potency=digest(px[use]),cells_hash=digest(cell[use]),
       year_min=int(year.min()),year_max=int(year.max()))
 return NS(first=first,q=pos,t=index,doc=doc[use],ep=ep[use],cell=cell[use],ids=ids,receptor=receptor,
      y=y[use],px=px[use],index=selected[use],info=info)
def run():
 for tag in FITS:
  c=cut(tag)
  a=cells(c);log(a.info,'peak',status())
  if tag==CAL:
   b=cells(c,True)
   check(not np.intersect1d(a.doc,b.doc).size and not np.intersect1d(a.ids,b.ids).size)
   log(b.info,'peak',status())
if __name__=='__main__':run()

