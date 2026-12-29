from joint_panel_record18 import *
import first_ballot18 as api
def study():
 fingerprint=D/'registration.npz'
 spec=jsonread(SPEC)
 assert sha(fingerprint)==spec['history']['registration']
 s=read(fingerprint)
 meta,y=labels(True)
 ids=np.arange(len(s['origin']),dtype='i4')
 bank=read(L/'first_study/mixed.npz')
 assert sha(L/'first_study/mixed.npz')==jsonread(L/'first_study/mixed.json')['data']
 root=BASE/'publication/results/horizon'
 for j,name in enumerate(DEV):
  rows=np.flatnonzero(s['sources']==j);ix=s['origin'][rows]
  path=root/('aggregate_'+name+'.npz')
  assert sha(path)==spec['history']['horizon_'+name]
  with np.load(path)as f:
   z=np.stack([f[k][ix]for k in api.CHANNEL],1)
  result,value=api.views(z)
  test=np.r_[2,3,2,len(ix)-1]
  each,a=api.views(z[test],batch=1)
  np.testing.assert_array_equal(result[test],each)
  np.testing.assert_array_equal(value[test],a)
  old=bank['original'][rows]
  print(name,len(rows),'changed heads',int((result[:,0]!=old[:,0]).sum()),'slots',int((result!=old).sum()))
  if j==0:
   d=pack_panel('offaxis','identity',meta,y,ids)
   for t in d.active_targets:
    valid=d.t==t
    rr=np.searchsorted(rows,d.ix[valid]);seen=result[rr]==t;prior=old[rr]==t;solo=bank['solo'][rows[rr]]==t
    if not seen.any()and not prior.any()and not solo.any():continue
    print(d.acc[t],int((d.y[valid]==1).sum()),'active at 1 2 4 12 and prior vs solo at 12')
    for label in (1,0):
     m=d.y[valid]==label
     print(label,*[int(x[m].any(1).sum())for x in [seen[:,:1],seen[:,:2],seen[:,:4],seen,prior,solo]])
if __name__=='__main__':study()
