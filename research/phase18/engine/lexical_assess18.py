"""Read sealed chemical/semantic forecasts and compare with matched controls."""
from paths18 import *
import citation_assess18 as audit
from metric_light18 import performance
import linked_assess18 as la
import argparse
from scipy.stats import rankdata
from scipy.special import log_expit
NOVEL=['event','signed','shared','attention','priority']
DIRECT=['chemical','common','selective']
def receipt(k,mode,seed,probe=None):
 if probe is not None:return probe
 title='lexical_'+k+'_'+mode+'_'+str(seed)
 notice=verified(title)
 assert notice['model']==mode and notice['panel']==k
 f=O/'lexicon'/k/(mode+'_'+str(seed)+'.npz')
 assert notice['files'][str(f.relative_to(R))]==sha(f)and notice['parity']>=10
 return read(f)
def infer(z,q,t,without=False):
 # This is the low-precision diagnostic replay of the two internal factors.
 # All ranking-only metrics use the primary uncompressed ordering.
 value=np.empty((len(q),2),'f')
 for i in range(0,len(q),8192):
  sl=slice(i,i+8192)
  a=z['molecule'][q[sl]].astype('f')
  b=z['recipient'][t[sl]].astype('f')
  value[sl]=np.einsum('ijk,ijk->ij',a,b)*z['scale'][None]
 value[:,1]+=z['offset'][q]+z['bias'][t]
 if without:value[:,1]=0
 return value
def measured(k,m,d,ix,axis,risk,z,seed):
 q,u,y=[d[v]for v in ('q','t','y')]
 scores=infer(z,ix[q],u,m=='no_sign')
 for typ,on in [('all',np.ones(len(y),bool)),('first',risk[u]),('supported',~risk[u])]:
  if on.sum()<20 or len(set(y[on]))<2:continue
  t=u[on];v=scores[on];a=y[on]
  for what,raw in [('association',v[:,0]),('status',v[:,1]),('retrieval',v[:,0]+log_expit(v[:,1]))]:
   if what=='status'and m=='no_sign':continue
   n,w=la.macro(raw,a,t);j,h=la.macro(raw,a,q[on])
   yield dict(panel=k,model=m,seed=seed,scope=typ,channel=what,measured=int(on.sum()),positive=int(a.sum()),
      available=int(z['present'][t].sum()),auc=la.auc(raw,a),both_target=n,within_target=w,both_molecule=j,within_molecule=h)
def reorder(order,m,z,ix,role):
 i,j=np.where(role[order])
 v=infer(z,ix[i],order[i,j],m=='no_sign')
 bonus=np.zeros(order.shape,'f')
 bonus[i,j]=v[:,0]+log_expit(v[:,1])
 # Preserve both universes' position masks. Compare retained evidence
 # with a reciprocal-rank preference computed inside each role.
 mask=role[order]
 rank=mask.cumsum(1)-1.
 center=bonus.sum(1)/mask.sum(1).clip(1)
 update=np.where(mask,(bonus-center[:,None]).clip(-5,5)-3.*np.log1p(rank.clip(0)), -1.e6)
 idx=np.argsort(-update,axis=1,kind='stable')
 placed=np.take_along_axis(order,idx,1)
 re=order.copy();re[i,j]=placed[i,rank[i,j].astype(int)]
 assert np.array_equal(role[re],mask)and np.array_equal(np.sort(re,axis=1),np.sort(order,axis=1))
 return re
def evaluate(k,modes,seed,subname,probe=None):
 ready='lexical_check_'+subname+'_'+k
 if probe is None and (J/(ready+'.json')).exists():verified(ready);return
 stats=[];comp=[];depth=[];rec=[];byid=[];meas=[];pred={};proof={}
 ix=bank=d=risk=masks=axis=None
 def add(label,rule,origin,order,mask):
  row,ap,yes=performance(d,mask,order)
  stats.append(dict(panel=k,model=label,seed=seed,method=rule,subset=origin,**row))
  if origin=='all'and k in ('offaxis','supported_late'):
   assert row['positive']==(1930 if k=='offaxis'else 38046)
  def contrast(base,op):
   a,p,good=pred[base,op,origin];assert np.array_equal(yes,good)
   n,h,l,minimum=la.ci(d['block'][yes],(ap-p)[yes])
   comp.append(dict(panel=k,model=label,seed=seed,method=rule,subset=origin,reference=base,reference_method=op,blocks=n,
    change=(ap-p)[yes].mean(),lo=h,hi=l,omit_min=minimum,active=row['active_hits']-a['active_hits'],weak=row['weak_hits']-a['weak_hits'],
    hit1=row['hit1']-a['hit1'],recall=row['recall10']-a['recall10']))
  if label!='archive':
   if '__'in rule:contrast('archive',rule.split('__')[0])
   for name in ('sequence','wrong','articles','cooperate'):
    if label in ('cooperate','direct','balanced','no_sign','ordinary')and name!=label and (name,rule,origin)in pred:
     contrast(name,rule)
  pred[label,rule,origin]=row,ap,yes
 def rank(model,method,order):
  for sub,mask in masks.items():add(model,method,sub,order,mask)
 for mode in modes:
  z=receipt(k,mode,seed,probe)
  if probe is None:proof[mode]=sha(J/('lexical_'+k+'_'+mode+'_'+str(seed)+'.json'))
  if ix is None:
   ix,bank,d,risk,masks,axis=audit.metadata(k,z['origin'])
   orig=z['origin']
   if k not in audit.c.LATE:masks['all']=np.ones(len(d['q']),bool)
   for gate,base in bank.items():rank('archive',gate,base)
  assert np.array_equal(z['origin'],orig)
  meas.extend(measured(k,mode,d,ix,axis,risk,z,seed))
  for typ,name,selection in [(True,'first',NOVEL),(False,'direct',DIRECT)]:
   if typ and k=='supported_late' or not typ and k=='offaxis':continue
   mask=risk if typ else ~risk
   for key in selection:
    order=z[key][ix]
    assert mask[order].all()and np.all(np.diff(np.sort(order,axis=1),axis=1)>0)
    if bank:rank(mode,name+'_'+key,order[:,:10])
    else:add(mode,name+'_'+key,name,order[:,:10],mask[d['t']])
    if typ:
     depth.extend(audit.detail(k,mode+'_'+key,order,d,mask[d['t']],axis,byid))
    if bank and key in ('common','priority','shared'):
     for gate,base in bank.items():
      updated=audit.insertion(base,order[:,:10],mask,'replace')
      rank(mode,gate+'__'+key,updated)
   for gate,base in bank.items():
    updated=reorder(base,mode,z,ix,mask)
    rank(mode,gate+'__boost_'+name,updated)
  del z
 output={'scores':stats,'effects':comp,'measured':meas,'nomination':depth,'proteins':byid}
 if probe is not None:return output
 files=[]
 for key,values in output.items():
  if not values:continue
  f=F/'lexicon'/subname/k/(key+'.tsv');table(f,values);files.append(f)
 done(ready,files,source=proof,program=sha(Path(__file__)),modes=modes,seed=seed,panel=k,anchors=la.RANK_PINS)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--modes',nargs='+',default='sequence articles wrong cooperate direct no_sign balanced ordinary'.split())
 p.add_argument('--panels',nargs='+',default=['2021_04','offaxis','supported_late'])
 p.add_argument('--seed',type=int,default=912372);p.add_argument('--label',required=True)
 a=p.parse_args();assert SCOPE=='publication'
 for k in a.panels:evaluate(k,a.modes,a.seed,a.label)
