"""Alias-normalised historical supervision for matched graph comparisons."""
from stereo_pack18 import *
from motif_teacher18 import peer_targets
D18=(RUN/'inputs/fixed'if ON_CX3 else OUT/'direction')/'direction18.npz'
PIN='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
INDEX=(MODELS/'spatial'if ON_CX3 else OUT/'spatial')/'axes.npz'
AXES='db2a61aebb9f64144731953042b1cae378f3e9bc345cb562070ffcef9fa96f6d'
OUTPUT=STORE/'response.npz';LOG=REPORT/'stereo_truth.json'
CODE=('stereo_truth18','motif_teacher18','stereo_pack18')
def build():
 f=FILES/'series_wide.npz'
 assert sha(D18)==PIN and sha(INDEX)==AXES and sha(f)==SOURCES[f.name]
 axis=read(INDEX,'ids','historical_groups','atoms')
 keys='lig t e doc source y px'.split()
 d=read(D18,'eligible',*['assay_'+x for x in keys])
 registered=read(f,'broad_index','identity_group')
 group=axis['historical_groups'];available=axis['ids'][:NVALID]
 assert np.all(available<H)and np.all(axis['ids'][NVALID:]>=H)
 assert len(axis['ids'])==NVALID+NQUERY and np.all(np.diff(axis['ids'])>0)
 np.testing.assert_array_equal(registered['identity_group'],group)
 i=np.searchsorted(registered['broad_index'],d['assay_lig'])
 np.testing.assert_array_equal(registered['broad_index'][i],d['assay_lig'])
 keep=np.isin(i,available)&d['eligible'][d['assay_t']]
 assert keep.sum()==826259
 raw=group[i[keep]];ref,lig=np.unique(raw,return_inverse=True);lig=lig.ravel()
 n=len(ref);protein=np.flatnonzero(d['eligible']).astype('i4');m=len(protein)
 assert m==2117
 target,end,doc,src,y,px=[d['assay_'+x][keep]for x in keys[1:]]
 assert np.array_equal(src,doc>=19053)and doc.max()<30000 and doc.min()>=0 and np.isin(end,[0,1]).all()
 ep=doc.astype('i8')*2+end
 t=np.searchsorted(protein,target);np.testing.assert_array_equal(protein[t],target)
 pairs,inv=np.unique(lig*m+t,return_inverse=True);inv=inv.ravel()
 row,col=np.divmod(pairs,m);K=len(row)
 sign=np.zeros(K,'u1');np.bitwise_or.at(sign,inv,(1<<y).astype('u1'))
 positive=sign==2;negative=sign==1;usable=positive|negative
 assert (K,positive.sum(),negative.sum(),(~usable).sum())==(690439,448004,236914,5521)
 assert np.isin(y,[0,1]).all()
 other,stats=peer_targets(lig,ep,t,n,m)
 ptr=np.r_[0,np.bincount(row,minlength=n).cumsum()].astype('i4')
 def mean(values,ids,count):
  c=np.bincount(ids,minlength=count)
  return np.bincount(ids,weights=values,minlength=count)/np.maximum(c,1),c
 # Exact quantitative doses must agree with the registered sign. A
 # contradictory molecule-target cell gets no absolute or relative label.
 numeric=np.isfinite(px)&usable[inv]&(y==(px>=6))
 grade,h=mean(np.tanh((px[numeric]-6.)/1.4),inv[numeric],K)
 episode,first,ix=np.unique((lig*60000+ep)*m+t,return_index=True,return_inverse=True)
 a,b=np.divmod(episode,m);ix=ix.ravel()
 scored=usable[inv[first]]
 _,batch=np.unique(a[scored],return_inverse=True);batch=batch.ravel()
 avg,count=mean(y[first[scored]],batch,int(batch.max())+1)
 known=count[batch]>1;relative=(y[first[scored]]-avg[batch])
 rank,r=mean(relative[known],inv[first[scored]][known],K)
 assert np.all(rank*(2.*positive-1.)>=0.)and np.all(grade*(2.*positive-1.)>=0.)
 def normalized(v):
  weight=np.bincount(row,weights=v,minlength=n)
  return v/np.maximum(1.,weight[row])
 label=np.stack([normalized(np.ones(K)),normalized(positive),positive,normalized(usable),
   grade,normalized(h>0),rank,normalized(r>0)],axis=1).astype('f')
 # All names referring to one chemical identity have unit total weight.
 # Sample exactly one valid conformation-bearing structure of the alias per
 # epoch with a fixed, matched seed. Neither papers nor duplicated records
 # multiply that weight. Assay labels always stay attached to that alias.
 eligible=np.flatnonzero(np.isin(group[available],ref))
 alias=np.searchsorted(ref,group[available][eligible]);ix=np.argsort(alias,kind='stable')
 checkpoint=np.r_[0,np.bincount(alias,minlength=n).cumsum()].astype('i4')
 addresses=eligible[ix].astype('i4')
 assert checkpoint[-1]==len(addresses)and np.all(np.diff(checkpoint)>0)
 assert (group[available][addresses]==np.repeat(ref,np.diff(checkpoint))).all()
 archive=dict(ptr=ptr,index=col.astype('i4'),value=label,receptor=protein,**other,
      roster=ref.astype('i4'),aliases=checkpoint,order=addresses,valid=axis['ids'],atoms=axis['atoms'])
 tags=dict(signed_cells=int(usable.sum()),active=int(positive.sum()),weak=int(negative.sum()),conflicts=int((~usable).sum()),
   dose_cells=int((h>0).sum()),panel_cells=int((r>0).sum()),mixed_cells=int((rank!=0).sum()),profiles=len(available),
   aliases=n,selected=len(addresses),represented_proteins=len(np.unique(col)),records_by_source=np.bincount(src).tolist(),peer=stats)
 return archive,tags
def register():
 return dict(code={x:sha(HERE/(x+'.py'))for x in CODE},training=PIN,axes=AXES,query_labels=0,scope='original_only',chemistry=SOURCES)
def verify():
 meta=json.loads(LOG.read_text())
 assert meta['configuration']==register()and meta['files'][OUTPUT.name]==sha(OUTPUT)
 z=read(OUTPUT)
 assert np.all(np.diff(z['valid'])>0)and z['valid'][NVALID]>=H>z['valid'][NVALID-1]
 assert z['value'].shape==(690439,8)and len(z['order'])==z['aliases'][-1]
 assert z['order'].max()<NVALID and z['order'].min()>=0
 assert np.isfinite(z['value']).all()and np.isfinite(z['peer_weight']).all()
 return z,sha(LOG)
def main():
 start=time.time();z,stats=build();log('historical graph labels',stats)
 if not ON_CX3:return
 compressed(OUTPUT,**z)
 done(LOG.stem,[OUTPUT],configuration=register(),summary=stats,seconds=time.time()-start)
 _,stamp=verify();log('verified historical graph teacher',stamp)
if __name__=='__main__':main()
