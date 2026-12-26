"""CPU development-only evidence for the independent-vs-library nomination contrast."""
from joint_panel_record18 import *
from joint_context18 import CHANNEL,SCORES,predict,reference,reduce_bank
def material():
 a,b=ledger(True);index=read(D/'registration.npz','origin','sources','direct_reps','cluster')
 assert sha(D/'registration.npz')==a['source_guard']
 assert sha(b/'independent.npz')==a['files']['independent']
 known=read(b/'independent.npz','known')['known']
 f=custody(['peers',*('horizon_'+k for k in DEV)],True)
 x=np.empty((len(index['origin']),6,184),'i2')
 for j,name in enumerate(DEV):
  path=f['horizon_'+name];ix=index['sources']==j;origin=index['origin'][ix]
  with np.load(path)as z:
   np.testing.assert_array_equal(z['origin'][origin],origin)
   for t,k in enumerate(CHANNEL):x[ix,t]=z[k][origin]
 y=reduce_bank(x,known)
 del x
 p=read(f['peers'],'ids','scores','methods')
 ix=p['methods'].tolist().index('mixed')
 query=np.flatnonzero(index['sources']==0).astype('i4')
 voters=index['direct_reps']
 lookup=np.full(y.shape[0],-1,'i4');lookup[voters]=np.arange(len(voters))
 peer=p['ids'][query,ix];sim=p['scores'][query,ix]
 assert (lookup[peer]>=0).all()
 print('reference',len(voters),y.shape,y.nnz,flush=True)
 return y[query],reference(y[voters]),lookup[peer],sim,index['cluster'][query],query
def assess():
 args=material()
 y,scale=predict(*args[:-1])
 ix=np.array([22,2,3,22,0,1650])
 one,gate=predict(args[0][ix],args[1],*(v[ix]for v in args[2:-1]),batch=3)
 for k in y:np.testing.assert_array_equal(one[k],y[k][ix])
 print('committed',{k:stamp(v)[:8]for k,v in y.items()})
 m,labels0=labels(True);d=pack_panel('offaxis','identity',m,labels0,args[-1])
 f=D/'first_study/local.npz'
 assert sha(f)=='9c8c2d7a1c81b6d44575933e01246afb574168184b1349692254eddb455c7612'
 out=read(f,'original','solo')
 z={**{k:a[args[-1]]for k,a in out.items()},**y}
 for k,v in z.items():
  a=accuracy(d,v[:,:10])
  r=a.measures
  print(k,round(r['map10'],5),r['A'],r['W'],r['targets'],r['A1'],r['W1'])
 print('coverage',*z.keys())
 for t in d.active_targets:
  for label in (1,0):
   idx=d.ix[(d.t==t)&(d.y==label)]
   profile=[str(int((v[idx,0]==t).sum()))+'/'+str(int((v[idx,:3]==t).any(1).sum()))for v in z.values()]
   if any(q!='0/0'for q in profile):print(d.acc[t],label,len(idx),*profile)
def gate_test():
 args=material()
 ids=args[-1]
 y,g=predict(*args[:-1])
 m,labels0=labels(True);d=pack_panel('offaxis','identity',m,labels0,ids)
 for k in ('rate','gain','context','spread','exclusive','popular'):
  info=g[k];z=y[k][:,0]
  r=d.ix[a:=((z[d.ix]==d.t)&(d.y==1))]
  for t in np.unique(d.t[a]):
   rows=info[d.ix[(d.t==t)&a]]
   print(k,d.acc[t],len(rows),np.median(rows,axis=0).round(3))
if __name__=='__main__':assess();gate_test()
