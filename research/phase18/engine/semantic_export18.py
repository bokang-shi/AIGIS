"""Pin prediction-only CPU assets from complete dated fits and check saved predictions."""
from semantic_fit18 import *
from semantic_runtime18 import Transfer,MODES as OFFER,SEEDS as WEIGHTS
from semantic_policy18 import predict
PIN='cb36202e7120cff2bc50ba8a694a73c8a3e12aea0a532d7f7fbfb4cd1b964fb2'
EXPORT='route_embeddings_v1'
@torch.inference_mode()
def main():
 assert SCOPE=='publication'and LOCAL and list(WEIGHTS)==SEEDS5
 if (J/(EXPORT+'.json')).exists():verified(EXPORT);return
 environment()
 d=episode('offaxis',seq_source(),False)
 assert np.array_equal(d.axis,np.arange(N))
 risk=d.risk.cpu().numpy();known=~risk;root=M/'transfer'/EXPORT
 norm=root/'anchor.npz'
 save(norm,mean=standard()[2],sd=standard()[3],risk=risk)
 files=[norm];evidence={}
 for name in OFFER:
  for seed in WEIGHTS:
   mode=name.removeprefix('weighted_')
   fit=token('after',name,seed);rawkey=marker('offaxis',name,seed)
   tr=verified(fit);fo=verified(rawkey)
   assert tr['package']==inputs()and tr['epochs']==16 and tr['model']==name and tr['seed']==seed
   assert max(v['last']for v in tr['history'].values())==2023 and fo['weights']==sha(J/(fit+'.json'))
   a=rebuild(file_net('after',name,seed),mode)
   latent,b=a.encode(d)
   raw=read(result('offaxis',name,seed),'recipient','bias','scale','present')
   assert np.array_equal(latent.half().cpu().numpy(),raw['recipient'])
   assert np.array_equal(b.cpu().numpy(),raw['bias'])and np.array_equal(raw.pop('present'),d.mask.cpu().numpy())
   assert np.array_equal(a.scales.clamp(1.,3.85).exp().cpu().numpy(),raw['scale'])
   params={k:v for k,v in parameters(a).items() if k.startswith(('query.','offset.'))or
                (mode!='direct' and (k in ('gain','mix','order')or k.startswith(('gate.','relate.'))))}
   if mode!='direct':params.update(donors=latent[~d.risk].cpu().numpy())
   f=root/(name+'_'+str(seed)+'.npz');save(f,**params,**raw);files.append(f)
   evidence[f.name]=dict(fit=fo['weights'],forecast=sha(J/(rawkey+'.json')))
   del a,latent,params,raw
 stamp('Prepared ten fixed projection heads. Comparing CPU and GPU')
 app=Transfer(root,known)
 x=foundation('2023_05/offaxis','ids','x','origin')
 m=read(I/'evaluation/offaxis_features.npz','molecule')['molecule'];assert np.array_equal(x['origin'],np.arange(len(m)))
 a=app.project(m,x['ids'],x['x'])
 y=np.array([9,1,10,1,5,0,188,192,2048,11,len(m)-1])
 w=app.project(m[y],x['ids'][y],x['x'][y])
 single=app.project(m[[9]],x['ids'][[9]],x['x'][[9]])
 ref=O/'market/selected.npz';assert sha(ref)==PIN
 z=read(ref);o=z['arm'];ix=z['origin'][o]
 drift={};orders={}
 for name in OFFER:
  rr=[]
  for j,seed in enumerate(WEIGHTS):
   u=read(result('offaxis',name,seed),'molecule','recipient','bias','scale','offset')
   for key in ('molecule','offset'):
    np.testing.assert_array_equal(a[name][j][key][y],w[name][j][key])
    np.testing.assert_array_equal(a[name][j][key][[9]],single[name][j][key])
   err=np.abs(a[name][j]['molecule'].astype('f')-u['molecule'].astype('f'))
   dev=np.abs(a[name][j]['offset']-u['offset'])
   diff=dict(mean=err.mean(),max=err.max(),changed=int((err>0).sum()),offset=dev.max())
   assert diff['max']<=.001 and diff['offset']<.00005,diff
   drift[name+'_'+str(seed)]=diff;rr.append(u)
  for k in ['sure_conditional','minimal_first_conditional']:
   base=z[k][o];cpu=predict(a[name],ix,base,risk);gpu=predict(rr,ix,base,risk)
   orders[name+'_'+k]=dict(queries=len(ix),positions=base.size,changed=int((cpu!=gpu).sum()),moved=int((cpu!=base).sum()))
   stamp('CPU vs archived GPU',name,k,orders[name+'_'+k])
  del rr
 done(EXPORT,files,experts=evidence,drift=drift,transfer=orders,direct=int(known.sum()),
      dim=N,rows=len(m),independent=len(y)+1,source={k:sha(HERE/k)for k in ['semantic_export18.py','semantic_runtime18.py','semantic_policy18.py']})
if __name__=='__main__':main()
