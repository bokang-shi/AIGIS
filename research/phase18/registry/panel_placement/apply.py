"""Call TemporalPanel.replace on signed stored forecasts without loading scorers."""
from contract import *
import portfolio
def rss():
 try:
  import psutil
  m=psutil.Process().memory_info()
  return round(getattr(m,'peak_wset',m.rss)/2**20,1)
 except ImportError:return None
def service(x):
 # replace() uses only these three tables. Do not initialize native or neural inference.
 sys.path.insert(0,str(CODE))
 from fixed import temporal18
 root=temporal18.ROOT
 if os.name=='nt':
  for p in (root/'venv/Lib/site-packages',root/'aigis/phase11/2026-12-12/lib'):
   if p.is_dir():sys.path.append(str(p))
 from fixed import series_service18
 import torch
 insist(not torch.cuda.is_initialized())
 for unit in (temporal18,series_service18,series_service18.gate):pinned(Path(unit.__file__))
 model=object.__new__(series_service18.TemporalPanel)
 model.axes=x.axes;model.known=x.known;model.compatible=x.compatible
 model.meta=dict(axis=AX,signature=SHA['service.json'])
 return model
def cut(x,ix):return {k:v[ix]for k,v in x.items()}
def verify_raw(model,tag):
 d=ingredients(tag,model)
 side=d.forecast;origin=d.origin
 audits={}
 for key,v in d.reference.items():
  fallback=d.facts['main_restricted'if 'main'in key else 'strict_restricted']
  test=model.replace(d.facts[key],fallback,side)
  same(test,v)
  audits[key]=dict(rows=len(v),positions=v.size,expected=digest(v),observed=digest(test))
  stamp(tag,'archive',key,len(v),'peak',rss())
 result=dict(origin=origin,index=d.rows)
 tests={};n=len(origin)
 for name in ORDERS:
  full=d.orders[name];body=d.direct
  t=time.perf_counter()
  merged=np.concatenate([portfolio.place(model,full[j:j+256],body[j:j+256],cut(side,slice(j,j+256)))for j in range(0,len(full),256)])
  elapsed=time.perf_counter()-t
  valid(merged)
  insist((merged[~model.compatible[full]]==full[~model.compatible[full]]).all())
  same(model.known[full],model.known[merged]);same(model.compatible[full],model.compatible[merged])
  check=np.r_[np.linspace(0,n-1,16,dtype='i4'),[1,1,n-1,0,4,2,4]]
  sample=portfolio.place(model,full[check],body[check],cut(side,check))
  same(sample,merged[check])
  times=[]
  for i in check:
   k=slice(i,i+1)
   t=time.perf_counter()
   single=portfolio.place(model,full[k],body[k],cut(side,k))
   times.append(time.perf_counter()-t)
   same(single,merged[k])
  alias=cut(side,check);alias['safe'][:]=False;alias['matches'][:,0]=True
  same(full[check],portfolio.place(model,full[check],body[check],alias))
  bad=body[check].copy();bad[:,[0,1]]=bad[:,[1,0]]
  try:portfolio.place(model,full[check],bad,cut(side,check))
  except ValueError as exc:insist('supported prefix'in str(exc))
  else:raise ValueError('prefixed body mismatch accepted')
  tests[name]=dict(positions=merged.size,slots=int(model.compatible[full].sum()),supported=int(model.known[full].sum()),
    order=digest(merged),input=digest(full),changed=int((merged!=full).any(1).sum()),ms=float(elapsed*1000),
    singles=len(check),repeats=len(check),aliases=len(check),median_single_ms=float(np.median(times)*1000))
  result[name]=merged
  stamp(tag,name,tests[name],'peak',rss())
 p=SAVE/(tag+'_service.npz')
 save(p,result)
 return dict(data=sha(p),origin=digest(origin),reference=audits,tests=tests)
def run():
 m=service(tables())
 stamp('table service live',rss())
 rec={tag:verify_raw(m,tag)for tag in CASES}
 cert=SAVE/'api.json'
 import torch
 insist(not torch.cuda.is_initialized())
 details=dict(archive=rec,source=SHA,placement=sha(HERE/'portfolio.py'),replay=sha(Path(__file__)),contract=sha(HERE/'contract.py'),
     design=sha(HERE/'DESIGN.md'),cuda=False,peak=rss(),mode='Signed tables and actual TemporalPanel.replace method, stored forecasts')
 if cert.exists():
  before=item(cert)
  for key in ('source','placement','replay','contract','design','cuda'):insist(details[key]==before[key])
  for k in CASES:insist(details['archive'][k]['data']==before['archive'][k]['data'])
 else:write(cert,details)
 stamp('verified',sha(cert),'peak',rss())
if __name__=='__main__':run()

