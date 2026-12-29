"""Common pre-reviewed development support. Summarise equally over screening arms."""
from six19 import *
import argparse,csv
KEYS=['choice','order','both']
def table(f,r):
 f.parent.mkdir(exist_ok=True,parents=True)
 with f.open('w',encoding='utf8',newline='')as stream:
  w=csv.DictWriter(stream,list(r[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(r)
def view(d,s,want):
 # Compounds with no selected panel are excluded from the subgroup by construction.
 ii=d.i[want[d.i]];sel=want[d.a]&want[d.b]
 if not len(ii)or not sel.sum():return [],None
 a=d.a[sel];b=d.b[sel]
 r=SimpleNamespace(i=ii,a=a,b=b,label=d.label,w=weights(d,ii,False),sw=weights(d,a,True))
 meta=dict(choices=len(ii),panels=len(np.unique(d.panel[ii])),identities=len(np.unique(d.identity[ii])),scaffolds=len(np.unique(d.scaffold[ii])),
   reversals=len(a),pair_arm_cells=len(np.unique(d.group[a])),arms=len(np.unique(d.doc[ii])),reversal_arms=len(np.unique(d.doc[a])))
 return [dict(method=name,**meta,**dict(zip(KEYS,totals(r,p))))for name,p in s.items()],r
def ste(g,u):
 _,ix=np.unique(g,return_inverse=True);v=np.bincount(ix.ravel(),weights=u)
 return np.sqrt(np.dot(v,v)*len(v)/max(1,len(v)-1))
def contrast(d,s,y,against):
 # Conditional linearisation. Choices are panel-weighted separately by arm.
 # For reversals, perturb both compounds and average again within each cell.
 delta=[a-b for a,b in zip(totals(d,s,True),totals(d,y,True))]
 res=[]
 for name,x,u,w in zip(KEYS,delta,(d.i,d.a,d.a),(d.w,d.sw,d.sw)):
  arm=d.doc[u]
  avg=float(w@x);byarm=np.bincount(arm,weights=w*x)[1:]*6.
  assert len(byarm)==6 and abs(avg-byarm.mean())<1e-6
  if name=='choice':
   inf=w*(x-byarm[arm-1])
   ep=ste(d.identity[u],inf);es=ste(d.scaffold[u],inf)
   et=float('nan')
  else:
   _,key,ct=np.unique(d.group[u],return_counts=True,return_inverse=True);key=key.ravel()
   mean=np.bincount(key,weights=x)/ct
   inf=w*(x-mean[key])
   e=np.r_[d.a,d.b];t=np.tile(inf,2)
   ep=ste(d.identity[e],t);es=ste(d.scaffold[e],t)
   et=ste(d.left[u].astype('i8')*2637+d.right[u],w*(x-byarm[arm-1]))
  sd=max(ep,es,et if np.isfinite(et)else 0.)
  leave=(6.*avg-byarm)/5.
  res.append(dict(metric=name,against=against,delta=avg,identity_se=ep,scaffold_se=es,pair_se=et,
      low=avg-1.96*sd,high=avg+1.96*sd,wins=int((byarm>0).sum()),arm_min=byarm.min(),arm_max=byarm.max(),
      leave_min=leave.min(),leave_max=leave.max()))
 return res
def combine(d,folder,scopes):
 root=X/'results/choice'/folder
 maps={};proof={};scores={}
 for scope in scopes:
  keys=None
  for arm in range(1,7):
   loc=root/scope/str(arm)
   mf=loc/'receipt.json';doc=json.loads(mf.read_text())
   assert doc['source']==DESC and doc['arm']==arm and doc['scope']==scope
   assert sha(loc/'scores.npz')==doc['sha256']
   if 'model'in doc:assert sha(loc/'models.json')==doc['model']
   proof[scope+'_'+str(arm)]=sha(mf)
   with np.load(loc/'scores.npz') as z:
    np.testing.assert_array_equal(z['rows'],np.flatnonzero(d.doc==arm))
    if keys is None:keys=list(map(str,z['names']))
    assert keys==list(z['names']) and len(keys)==len(set(keys))
    for k,v in zip(keys,z['scores']):scores.setdefault(scope+'__'+k,np.full(len(d.doc),np.nan))[z['rows']]=v
  z=np.stack([scores[scope+'__'+k]for k in keys])
  assert np.isfinite(z).all()
  maps[scope]=z.mean(0);scores[scope+'__mean']=maps[scope]
  scores[scope+'__half']=.5*(maps[scope]+d.pool_contrast_standard_addition)
  if folder.startswith('linear'):
   scores[scope+'__blind']=np.mean([v for k,v in zip(keys,z) if 'share0_'in k],axis=0)
   scores[scope+'__offset']=np.mean([v for k,v in zip(keys,z) if 'share0_'not in k],axis=0)
 full=[maps[k]for k in scopes if k!='sham']
 scores['committee']=np.mean(full,axis=0)
 scores['committee_half']=.5*(scores['committee']+d.pool_contrast_standard_addition)
 return scores,proof
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='linearBCP');p.add_argument('--scopes',default='basic,own,sibling,sham,full')
 cfg=p.parse_args();d=load()
 out=X/'results/choice'/cfg.name/'report';out.mkdir(exist_ok=True,parents=True)
 scores,proof=combine(d,cfg.name,cfg.scopes.split(','))
 allscores={**source_controls(d),**scores}
 mainset,m=view(d,allscores,np.ones(len(d.doc),bool))
 assert np.allclose(m.w,d.w) and np.allclose(m.sw,d.sw)
 best={k:max([r for r in mainset if r['method']in scores and not r['method'].startswith(('sham__','control__'))],key=lambda a:a[k])['method']for k in KEYS}
 keep=list(dict.fromkeys(list(source_controls(d))+['committee','committee_half']+list(best.values())+
        [k for k in scores if k.endswith(('__mean','__offset','__blind'))]))
 print('winners on development only',best,flush=True)
 for key in ('committee','committee_half',*best.values(),'PPB3','PPB4'):print(key,display(d,allscores[key]))
 tables={};tables['summary']=mainset
 sub={k:allscores[k]for k in keep}
 slices={'arm'+str(j):d.doc==j for j in range(1,7)}
 slices.update(gpcr=d.kind_gpcr,kinase=d.kind_kinase,other=d.kind_other,no_pair=d.support_pairs==0,no_exact_W=~d.diagnostic_exactW,far=d.nearest<.4,
     no_direct_W_on_pair=(d.support_first==0)&(d.support_second==0),endpoint_0=d.ep==0,endpoint_1=d.ep==1)
 tables['strata']=[dict(stratum=k,**r) for k,m in slices.items()for r in view(d,sub,m)[0]]
 tables['contrasts']=[dict(method=k,**r) for k in keep if k in scores
   for base in ('ordinary','BCP','BCP_exposure','PPB3','PPB4','own__mean','sham__mean') if base in sub and base!=k
   for r in contrast(d,sub[k],sub[base],base)]
 for file,data in tables.items():table(out/(file+'.tsv'),data)
 leaders=list(dict.fromkeys(['committee','committee_half']+list(best.values())))
 save(out/'selected.npz',names=leaders,scores=np.stack([sub[k]for k in leaders]).astype('f8'))
 paths={p.name:sha(p) for p in out.glob('*') if p.suffix in ('.tsv','.npz')}
 (out/'verified.json').write_text(json.dumps(dict(code=sha(Path(__file__)),inputs=proof,data=DESC,files=paths,
      job=os.getenv('PBS_JOBID'),development=best),indent=1)+'\n')
if __name__=='__main__':main()
