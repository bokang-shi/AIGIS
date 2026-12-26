"""Increment of measured-response variation beyond generic chemistry and exposure."""
import scale as historical_scale
from scale import *
RANKTEST=HERE_LOCAL/'RANK_TEST.md'
LAND=('common','opportunity','static','joint')
METHODS_LOCAL=('joint','opportunity','static','null','opposite','common','response','linear','binary','raw','exposure','shuffled','reverse','wrong_map')
def proof():
 return dict(plan=sha(RANKTEST),increment=sha(Path(__file__)),calibration=sha(WORK/'calibration_scale.json'),
        machinery=sha(HERE_LOCAL/'measure_history.py'),fit=code())
def coordinate(x,via,cfg,control=False):
 def value(key):
  k=cfg[key]
  col='shuffled'if control and key=='response'else 'linear_null'if control and key=='linear'else key
  raw=x[via+'_'+col].astype('f8')
  common=x['average_'+col].astype('f8')
  s=np.arcsinh(raw/k['molecule'])
  g=np.arcsinh(common/k['mean'])
  return (s-k['projection']*g)*x[via+'_ok'],g
 exp,_=value('exposure')
 linear,gen=value('linear');local,_=value('response')
 return np.column_stack([gen,exp,linear,local])
def paired(x,p,width):
 idx=np.arange(width)
 v=x[p.p][:,idx]-x[p.n][:,idx]
 def loss(b):
  score=v@b
  err=np.logaddexp(0.,-score)
  grad=v.T@(-p.weights*expit(-score))+.01*b
  return p.weights@err+.005*(b@b),grad
 result=minimize(loss,np.zeros(width),jac=True,bounds=[(0.,3.)]*width,method='L-BFGS-B',options=dict(ftol=2.e-10))
 check(result.success)
 b=np.zeros(4);b[:width]=result.x
 score=v@result.x
 auc=float(np.sum(((score>0)+.5*(score==0))*p.weights))
 return dict(beta=b.tolist(),objective=float(result.fun),auc=auc)
def estimate():
 a,x=fields_early();cfg=scales()
 summary={}
 for via in VIAS:
  p=pairdata(a,x[via+'_ok'])
  u=coordinate(x,via,cfg[via])
  summary[via]={key:paired(u,p,j+1)for j,key in enumerate(LAND)}
  for key,v in summary[via].items():log(via,key,round(v['auc'],5),np.round(v['beta'],4))
 p=WORK/'joint_recipe.json'
 note(p,dict(registration=proof(),coefficients=summary,authority=sha(WORK/'calibration.json')))
 log('frozen',sha(p))
def registered():
 cfg=scales();r=item(WORK/'joint_recipe.json')
 check(r['registration']==proof()and r['authority']==sha(WORK/'calibration.json'))
 return cfg,r['coefficients']
def predict_role(x,via,cfg,fits):
 z=transform(x,via,cfg)
 f=coordinate(x,via,cfg[via])
 b=coordinate(x,via,cfg[via],True)
 dot=lambda t,u:np.einsum('ij,j->i',t,np.asarray(u,dtype='f8'),optimize=False)
 for key in LAND:z[key]=dot(f,fits[via][key]['beta'])
 beta=fits[via]['joint']['beta']
 z['null']=dot(f[:,:2],beta[:2])+dot(b[:,2:],beta[2:])
 z['opposite']=dot(f[:,:2],beta[:2])-dot(f[:,2:],beta[2:])
 z['specific_linear']=f[:,2]
 z['specific_local']=f[:,3]
 z['nuisance_fixed']=dot(f[:,:2],beta[:2])
 return {k:np.asarray(v,'f')for k,v in z.items()}
def assign(x,risk,recipe):
 cfg,fits=recipe
 known=predict_role(x,'direct',cfg,fits)
 novel=predict_role(x,'neighbour',cfg,fits)
 return {k:np.where(risk,novel[k],known[k])for k in known}
def negative(model):
 # Repeat the within-cell randomization used by the nonlinear historical fit.
 a=model.a
 rng=np.random.default_rng(SEED);out=np.zeros(len(a.q),'f8')
 for j,b in enumerate(a.first[:-1]):
  e=a.first[j+1];m=e-b
  y=rng.permutation(a.y[b:e].astype('f8'))
  out[b:e]=(m/(m+8.))**.5*(y/y.sum()-(1-y)/(m-y.sum()))
 check(abs(np.bincount(a.t,weights=out)).max()<1.e-7)
 m=csr_matrix((out.astype('f'),(a.t,a.q)),shape=(len(a.receptor),len(a.ids)),dtype='f')
 m.sum_duplicates();m.sort_indices()
 return m
if __name__=='__main__':estimate()

