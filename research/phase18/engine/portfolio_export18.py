"""The prior-only parameters needed for the market ordering service."""
from time_evaluate18 import load_estimate
from paths18 import *
def export():
 assert SCOPE=='publication'and LOCAL
 name='portfolio_rates'
 if (J/(name+'.json')).is_file():return verified(name)
 p,_,ep=load_estimate('2023_05','event')
 a,_,ap=load_estimate('2023_05','active')
 assert np.array_equal(p['risk'],a['risk'])
 f=O/'spatial/historical.npz'
 assert sha(f)=='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
 x=read(f,'site_mean','site_sd','cover_standard_mean','cover_standard_sd','site_counts','cover_standard_counts','known')
 assert np.array_equal(x['known'],~p['risk'])
 values={'known':x['known']}
 for key in ('site','cover_standard'):
  values[key+'_counts']=x[key+'_counts'].sum(0)
  for t in ('mean','sd'):values[key+'_'+t]=x[key+'_'+t]
 for key in ('biology','closed','change','recent'):
  y=.6*p[key+'_combined']+.4*a[key+'_combined']
  values[key]=y-y[p['risk']].mean()
 check=M/'timeline/inference.npz'
 assert sha(check)=='89c306c54cf8bedc213580be66e643672deea42cf6c1d204a59151a5496da1da'
 np.testing.assert_array_equal(values['closed'],read(check,'closed')['closed'])
 assert all(v.shape==(20429,)and np.isfinite(v).all()for v in values.values())
 out=M/'market/rates.npz';save(out,**values)
 done(name,[out],source=sha(f),active=ap,event=ep,code=sha(Path(__file__)))
 return verified(name)
if __name__=='__main__':print(export()['files'])
