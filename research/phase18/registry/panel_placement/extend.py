"""Obtain optional mixed slate decisions and strict historical comparators."""
from apply import *
from reconstruct import validate
sys.path.insert(0,str(CODE))
GUARDIAN='c892285e381cd3a75ad942258a295343d7812918583d1537222721a32131ade4'
pinned(CODE/'fixed/series_guard18.py',GUARDIAN)
import alternate
from fixed import series_guard18 as guard
EXP=('strict_open','temporal_open')
FIRST='bfc620d1e500d71b49f0b86e4e606ebdd2eb1945d82651d477f1df9c890a2835'
def source():
 validate()
 first=item(pinned(SAVE/'analysis.json',FIRST))
 return dict(early=FIRST,design=sha(HERE/'EXTENSION.md'),guard=GUARDIAN,api=sha(HERE/'alternate.py'),code=sha(Path(__file__)))
def material(m,tag):
 d=ingredients(tag,m);body=d.facts['strict_restricted']
 k=BANK/('offaxis_panel.npz'if tag=='offaxis'else'service_supported_top.npz')
 h=subset(read(pinned(k),'origin','response'),d.origin)
 d.forecast['response']=h['response']
 insist(np.isfinite(h['response']).all())
 return d
def run(m,tag):
 d=material(m,tag);body=d.facts['strict_restricted']
 cross=m.replace(body,body,d.forecast)
 response=guard.apply(body,body,d.forecast,m.axes,m.known,m.compatible,'third','observed')
 if tag=='supported_late':
  s=read(pinned(BANK/'registered/evaluation/full_service.npz'),'origin','strict_restricted__protected','strict_restricted__guard')
  same(s['origin'],d.origin);same(cross,s['strict_restricted__protected']);same(response,s['strict_restricted__guard'])
 out=dict(origin=d.origin,strict_original=body,strict_combined=cross,strict_response=response)
 verify={}
 for key,full in d.orders.items():
  h=read(SAVE/(tag+'_controls.npz'),key+'__head')[key+'__head']
  for name in alternate.RULES+EXP:out[key+'__'+name]=np.empty_like(full)
  for start in range(0,len(full),256):
   ix=slice(start,start+256)
   original=full[ix];measured=d.direct[ix];strict=body[ix]
   selected=alternate.decisions(m,original,measured,cut(d.forecast,ix),strict,alternate.RULES)
   for k,x in selected.items():out[key+'__'+k][ix]=x
   for k,b in [('strict_open',strict),('temporal_open',cross[ix])]:
    # Diagnostic only. Never export through the public decision API.
    out[key+'__'+k][ix]=guard.rank.exchange(original,b,m.known)
  same(out[key+'__head'],h)
  checks=np.r_[np.linspace(0,len(full)-1,19,dtype=int),[1,0,5,5,2]]
  for i in checks:
   ix=slice(i,i+1)
   s=alternate.decisions(m,full[ix],d.direct[ix],cut(d.forecast,ix),body[ix],alternate.RULES)
   for k,y in s.items():same(y,out[key+'__'+k][ix])
  masked=cut(d.forecast,checks)
  masked['safe'][:]=False;masked['matches'][:,0]=True
  s=alternate.decisions(m,full[checks],d.direct[checks],masked,body[checks],alternate.RULES)
  for v in s.values():same(v,full[checks])
  N=int(0)
  for k in alternate.RULES+EXP:
   z=out[key+'__'+k];valid(z)
   safe=m.known if k in EXP else m.compatible
   same(safe[z],safe[full]);same(z[~safe[full]],full[~safe[full]])
   N+=z.size
  verify[key]=dict(positions=N,checked=len(checks)*len(alternate.RULES)*10,alias=len(checks)*len(alternate.RULES)*10)
  stamp(tag,key,verify[key],'peak',rss())
 p=SAVE/(tag+'_extension.npz')
 save(p,out)
 return dict(data=sha(p),variants=list(alternate.RULES),diagnostic=list(EXP),tests=verify,bytes=p.stat().st_size)
def main():
 inputs=source();m=service(tables())
 history={k:run(m,k)for k in CASES}
 p=SAVE/'extension.json'
 write(p,dict(inputs=inputs,sets=history))
 stamp('locked secondary',sha(p))
if __name__=='__main__':main()

