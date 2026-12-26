"""Historical within-cell paired calibration. Never uses a later panel."""
from measure_history import *
VIAS=('direct','neighbour')
ARCS=('response','raw','binary','linear','shuffled','reverse','average','exposure','wrong_map')
def fields_early():
 path=WORK/'calibration.npz'
 r=item(path.with_suffix('.json'))
 check(r['code']==sha(HERE_LOCAL/'measure_history.py')and r['weights']==sha(WORK/(CAL+'_weights.json'))and r['links']==sha(WORK/(CAL+'_links.json')))
 with np.load(pin(path,r['candidate']),allow_pickle=False)as f:out={k:f[k]for k in f.files}
 a=cells(cut(CAL),True)
 check(a.info==r['source']and np.array_equal(out['exposure'],a.index)and str(out['axis'])==AX)
 return a,out
def pairdata(a,ok):
 pos=[];neg=[];counts=[];cells=[]
 for i,j in enumerate(a.first[:-1]):
  ids=np.arange(j,a.first[i+1])
  check(np.all(ok[ids]==ok[j]))
  if not ok[j]:continue
  positive=ids[a.y[ids]==1];weak=ids[a.y[ids]==0]
  size=len(positive)*len(weak)
  check(size>0)
  pos.append(np.repeat(positive,len(weak)));neg.append(np.tile(weak,len(positive)))
  counts.append(size);cells.append(j)
 p=np.concatenate(pos);n=np.concatenate(neg)
 c=np.asarray(counts);weights=np.repeat(1./c,c)/len(c)
 return NS(p=p,n=n,weights=weights,counts=c,cells=np.asarray(cells),ok=ok,
   info=dict(assays=len(c),papers=len(np.unique(a.doc[cells])),events=int(ok.sum()),pairs=len(p),
             targets=len(np.unique(a.t[cells]))))
def fit_scale(x,pairs):
 d=x[pairs.p]-x[pairs.n]
 w=pairs.weights
 def objective(v):
  y=-v[0]*d
  loss=np.sum(w*np.logaddexp(0,y))+.0025*v[0]*v[0]
  grad=-np.sum(w*expit(y)*d)+.005*v[0]
  return loss,np.array([grad])
 r=minimize(objective,[.1],jac=True,bounds=[(0.,3.)],method='L-BFGS-B',options=dict(ftol=1.e-12))
 check(r.success and np.isfinite(r.x).all())
 sign=(d>0)+.5*(d==0)
 return dict(scale=float(r.x[0]),loss=float(r.fun),auc=float((sign*w).sum()),all_pairs=float(sign.mean()))
def prep(x,g,p):
 # Estimate response to a generic ligand and its orthogonal remainder independently.
 sx=max(1.e-6,float(np.quantile(abs(x[p.ok]),.70)))
 sg=max(1.e-7,float(np.quantile(abs(g[p.ok]),.70)))
 x=np.arcsinh(x.astype('f8')/sx)
 g=np.arcsinh(g.astype('f8')/sg)
 d=x[p.p]-x[p.n];h=g[p.p]-g[p.n]
 coef=float((d*h*p.weights).sum()/(1.e-9+(h*h*p.weights).sum()))
 a=x-coef*g
 return dict(molecule=sx,mean=sg,projection=coef,
   raw=fit_scale(x,p),average=fit_scale(g,p),response=fit_scale(a,p))
def calibrate():
 a,o=fields_early()
 recipe={};sets={}
 for via in VIAS:
  p=pairdata(a,o[via+'_ok'])
  sets[via]=p.info
  recipe[via]={}
  for key in ('response','binary','linear','exposure'):
   row=prep(o[via+'_'+key],o['average_'+key],p)
   recipe[via][key]=row
   log(via,key,p.info['assays'],[(arm,round(row[arm]['auc'],4),round(row[arm]['scale'],4))for arm in ('average','raw','response')])
  check(p.info['assays']>100)
 proof=dict(recipe=recipe,sets=sets,scale=sha(Path(__file__)),source=sha(WORK/'calibration.json'),
   scope='Pre-2018 fit and unseen 2018-19 papers and chemistries, per-cell mean paired log loss, nonnegative scale.')
 note(WORK/'calibration_scale.json',proof)
 return recipe
def scales():
 rec=item(WORK/'calibration_scale.json')
 check(rec['scale']==sha(Path(__file__))and rec['source']==sha(WORK/'calibration.json'))
 return rec['recipe']
def transform(raw,via,recipe):
 # Raw scores have no contribution from a receptor intercept.
 ok=raw[via+'_ok']
 score={}
 for key in ('response','binary','linear','exposure','shuffled','wrong_map'):
  if key=='wrong_map'and via=='direct':continue
  config=recipe[via]['response'if key in ('shuffled','wrong_map')else key]
  original=via+'_'+('mismatch'if key=='wrong_map'else key)
  g=raw['average_'+('response'if key=='wrong_map'else key)]
  s=np.arcsinh(raw[original].astype('f8')/config['molecule'])
  average=np.arcsinh(g.astype('f8')/config['mean'])
  adjusted=(s-config['projection']*average)*ok
  score[key]=adjusted*config['response']['scale']
  if key=='response':
   score['raw']=s*config['raw']['scale']*ok
   score['average']=average*config['average']['scale']
   score['diagnostic']=adjusted
   score['generic']=average
   score['raw_diagnostic']=s
   score['reverse']=-score[key]
  if key in ('shuffled','wrong_map'):score[key+'_diagnostic']=adjusted
 if via=='direct':
  score['wrong_map']=score['response'].copy()
  score['wrong_map_diagnostic']=score['diagnostic'].copy()
 check(set(ARCS)<=set(score))
 return {k:np.asarray(x,'f')for k,x in score.items()}
def shape(raw,recipe,is_unfamiliar):
 direct=transform(raw,'direct',recipe);other=transform(raw,'neighbour',recipe)
 return {k:np.where(is_unfamiliar,other[k],direct[k])for k in direct}
def advantage(x):
 # Half the estimated sign log-odds shift to first order, saturating at plus or minus 0.8.
 return (.8*np.tanh(x.astype('f8')/1.6)).astype('f')
if __name__=='__main__':calibrate()

