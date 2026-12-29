"""Independent reproduction on the complete approved 47,751-case pair of development panels."""
from paths18 import *
from portfolio_service18 import select
from portfolio18 import SOURCES
GUARDS={
'evaluation/broad_joint/registration.npz':'ce287d5b6f15889c9f10d92136c3643cdab012711f4848dacd1d161ba7e8a894',
'evaluation/broad_joint/first_study/local.npz':'9c8c2d7a1c81b6d44575933e01246afb574168184b1349692254eddb455c7612',
'publication/models/market/rates.npz':'5370ae79246190e84999ee75f247134132ce7f6523e990cb12657d7492f577b8',
'publication/results/market/selected.npz':'cb36202e7120cff2bc50ba8a694a73c8a3e12aea0a532d7f7fbfb4cd1b964fb2'}
def check():
 assert LOCAL and SCOPE=='publication'
 for k,h in GUARDS.items():assert sha(R/k)==h,k
 d=read(O/'market/selected.npz');names=read(R/'evaluation/broad_joint/registration.npz','sources','origin')
 ref=read(R/'evaluation/broad_joint/first_study/local.npz')
 prior=read(M/'market/rates.npz');history=(prior['site_counts'],prior['cover_standard_counts'])
 known=prior['known'];total=len(d['arm'])
 assert total==47751 and all(np.array_equal(names[k],ref[k])for k in names)
 assert np.array_equal(d['arm'],ref['sources']==0)and np.array_equal(d['origin'],ref['origin'])
 summary={}
 for code,panel in enumerate(['offaxis','supported_late']):
  ix=np.flatnonzero(names['sources']==code)
  source=O/'timeline'/('slate_'+panel+'.npz')
  v=verified('time_nominate_'+panel,False)
  assert v['files'][str(source.relative_to(R))]==sha(source)
  key=d['origin'][ix];z={}
  with np.load(source,allow_pickle=False)as f:
   j=np.searchsorted(f['origin'],key)
   assert np.array_equal(f['origin'][j],key)
   for h in (*SOURCES,'closed_reverse'):z[h]=f[h][j,:12].copy()
  for h in ('original','solo'):z[h]=ref[h][ix]
  a={h:d[h][ix]for h in ('sure','minimal_first')}
  ranks,details=select(a,z,history,known)
  stats={}
  for rule,baseline in [('protected','sure'),('explore','minimal_first')]:
   out=ranks[rule]
   np.testing.assert_array_equal(out,d[baseline+'_conditional'][ix])
   stats[rule]=dict(positions=int(out.size),changes=int(np.count_nonzero(out!=a[baseline])),
      altered=int((out!=a[baseline]).any(1).sum()),sha256=hashlib.sha256(out.astype('i2').tobytes()).hexdigest())
  for check in ([15,22,4,15,7,len(ix)-1],[7]):
   sub,_=select({k:v[check]for k,v in a.items()},{k:v[check]for k,v in z.items()},history,known)
   for r in ranks:np.testing.assert_array_equal(sub[r],ranks[r][check])
  summary[panel]=dict(controls=stats,eligible=len(ix),series=sha(source))
 files={n:sha(Path(__file__).with_name(n))for n in ['portfolio_service18.py','portfolio18.py','rank_value_policy18.py','portfolio_archive18.py']}
 summary.update(program=files,sources=GUARDS)
 p=F/'market/order_parity.json'
 if p.exists():assert summary==load(p)
 else:write(p,summary)
 print(summary['offaxis'],summary['supported_late'])
if __name__=='__main__':check()
