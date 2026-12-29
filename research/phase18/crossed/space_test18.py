"""Local all-molecule registration and deterministic geometry smoke check."""
from space_shape18 import *
init()
for tag in TAGS:
 h=inputs(tag);tic=time.time()
 ix=np.linspace(1,len(h['sm'])-2,7,dtype=int)
 for j in ix:
  row=j,h['sm'][j],h['digests'][j]
  b=prep(row)
  assert np.isfinite(np.concatenate(list(b.values()))).all()
  if j==ix[0]:
   c=prep(row)
   for k,v in b.items():np.testing.assert_allclose(v,c[k],atol=1.e-6,rtol=1.e-6)
  print(tag,j,b['meta'],round(time.time()-tic,2))
for tag in TAGS:
 h=inputs(tag)
 for i in range(len(h['sm'])):original((i,h['sm'][i],h['digests'][i]))
 stamp(tag,'identity',len(h['sm']),rdBase.rdkitVersion)
