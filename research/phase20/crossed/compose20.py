"""Recompose the two double-cold source panels from fixed, authenticated forecasts."""
from base20 import *
PINS={
 'bindingdb':('c78787e365f315b7a4eb52573309227c6ab6fc5f6a3993ec58677d42e10ee205','050a9ff9dd8f911083555982b4a55256a9a10c90fed3aee1f37225371b7258fd'),
 'biosnap':('8de6cf1f98afe1c0858e687533d965c635725170c9c5d3654aed8574efa9d473','0bbd679d04e4273621930fcb7f1bcab22479dc1a8b6225ac0cac35ac0a0d018d')}

def issue(tag):
 mapping,ensemble=PINS[tag]
 series=RUN/'series_a/report'/tag/'verified.json'
 trails=RUN/'trails_b/report'/tag/'verified.json'
 assert sha(series)==mapping and sha(trails)==ensemble
 loc=RUN/'series_a/fits'/tag
 g={r['key']:r['fit']for r in get(series)['models']}
 t=trails.parent/'forecasts.npz'
 assert sha(t)==get(trails)['files']['forecasts.npz']
 archive=array(t);result={}
 for sd,(z,f)in prepare(tag).items():
  np.testing.assert_array_equal(z['fold'],archive['fold'+str(sd)])
  u={k:v for k,v in zip(archive['names'].tolist(),archive[str(sd)].T)}
  l={}
  for c in range(16):
   key=f'{sd}_{c:02d}'
   path=loc/(key+'.npz')
   assert sha(path)==g[key]
   q=array(path,['test','names','x'])
   _,dst=cut(z['fold'],c)
   np.testing.assert_array_equal(dst,q['test'])
   for k,v in zip(q['names'].tolist(),q['x'].T):
    if k not in l:l[k]=np.full(len(z['y']),np.nan)
    l[k][dst]=.35*v
  for name in ('midpoint','reference','initial','point_base'):
   np.testing.assert_allclose(f[name],u[name],atol=1.e-7)
  marker=0.5*(f['point_base']-f['reference'])
  previous=f['midpoint']
  start=previous if tag=='bindingdb'else u['previous']
  s={k:u[k]for k in ('midpoint','reference','initial','point_base','dual','cooperative','f_cooperative')}
  s['deweighted']=previous+l['independent']
  s['series_base']=previous+l['series']+marker
  for role in ('aligned','shuffled'):
   a=u['dual' if role=='aligned' else 'f_dual']-previous
   s[role]=start+a
   for key in ('independent','series','family','both'):
    y=start+a+l[key]
    s[role+'_'+key]=y
    s[role+'_'+key+'_shared']=y+marker
    s[role+'_'+key+'_conditional']=y+2*marker
  # Equal sharing of two change mechanisms. No new target-specific weights.
  s['shared']=start+u['dual']-previous+.5*(l['family']+l['independent'])+marker
  s['reported']=start+u['dual']-previous+.5*(l['family']+l['independent'])
  result[sd]=(z,s)
 design={'study':mapping,'trails':ensemble,'program':sha(Path(__file__)),'rule':'development, no new fit'}
 sign_report(tag,RUN/'compromise_a',result,'shared',design,[],['deweighted','dual','cooperative','shuffled_independent_shared'])
if __name__=='__main__':
 with threadpool_limits(1):
  with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(issue,list(PINS)))
