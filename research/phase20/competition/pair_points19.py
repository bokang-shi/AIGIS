"""Evaluate frozen paired operating points against the archived public test splits."""
from pair_threshold19 import *
from sklearn.metrics import roc_auc_score,average_precision_score
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
LOCKED='39c224f41edd9ff8420ec94d3d148149e06dd6efffccf5462327238451f7a814'
def measures(v,y):
 tp=y@v;pp=v.sum(0);pos=y.sum();n=len(y)
 return dict(predicted=pp,tp=tp,fp=pp-tp,fn=pos-tp,precision=tp/np.maximum(pp,1.),
   recall=tp/pos,mcc=(tp*n-pp*pos)/np.sqrt((pp*(n-pp)*pos*(n-pos)).clip(1.)),
   F05=1.25*tp/(.25*pos+pp),F1=2*tp/(pos+pp),F2=5*tp/(4*pos+pp))
def truth(tag,z):
 p=ROOT/'external/cpdata/dataset'/FOLDERS[tag]/'test.csv'
 f=pd.read_csv(p,usecols=['SMILES','Target Sequence','Label'],na_filter=False)
 n=len(z['y']);q=z['drug'][n:];t=z['t'][n:]
 with np.load(D/(tag+'.npz'))as packet:
  for x,y,k in [('SMILES','sm',q),('Target Sequence','seq',t)]:
   v=packet[y]
   # Compare only the distinct submitted text strings, in bounded chunks.
   for i in range(0,len(k),256):
    assert f[x].iloc[i:i+256].tolist()==v[k[i:i+256]].tolist(),(tag,x,i)
 labels=f['Label'].to_numpy(dtype=float);assert np.isin(labels,[0.,1.]).all()and len(labels)==len(q)
 return labels,z['connect'][q],t,sha(p)
def budget(p,f):
 # Exact expected selection at a tied cutoff, reporting fractional counts if necessary.
 n=max(1,int(round(len(p)*f)))
 t=np.partition(p,len(p)-n)[len(p)-n];strict=p>t;tie=p==t
 y=strict.astype(float)+tie.astype(float)*((n-strict.sum())/tie.sum())
 assert np.isclose(y.sum(),n)
 return y
def bootstrap(v,y,units,rng,reps=3000):
 # Shared group draw for both methods and every point. Exact multinomial group counts.
 names,g=np.unique(units,return_inverse=True);m=len(names)
 idx=csr_matrix((np.ones(len(y)),(g.ravel(),np.arange(len(y)))),shape=(m,len(y)))
 desc=idx@np.column_stack([v*y[:,None],v,y])
 mat=[];mapp=np.arange(v.shape[1])
 for start in range(0,reps,128):
  wt=rng.multinomial(m,np.full(m,1./m),size=min(128,reps-start)).astype(float)
  q=wt@desc;tp=q[:,mapp];p=q[:,mapp+len(mapp)];a=q[:,-1:]
  mat.append(np.stack([tp/np.where(p>0,p,np.nan),tp/np.where(a>0,a,np.nan)],axis=-1))
 return np.concatenate(mat)
def examine(tag,plan,reference,tables,check_only=False):
 z,validation,x,ok,files=data(tag)
 assert plan['files']==files and plan['validation']==len(validation)
 y,drug,t,source=truth(tag,z);v=x[len(validation):]
 meta=dict(task=tag,queries=len(y),positives=int(y.sum()),drugs=len(np.unique(drug)),targets=len(np.unique(t)))
 keys=[];mask=[];auc={};ap={}
 for j,name in enumerate(MODELS):
  p=v[:,j];au=roc_auc_score(y,p);a=average_precision_score(y,p);auc[name]=au;ap[name]=a
  selects=plan['points'][name]
  for rule,cfg in selects.items():
   keys.append((name,rule));mask.append((p>=cfg['threshold']).astype(float))
  for w,f in plan['budgets'].items():
   keys.append((name,'budget'+w));mask.append(budget(p,f))
 flags=np.column_stack(mask);metrics=measures(flags,y);rows=[]
 for j,(name,rule)in enumerate(keys):
  cut=plan['points'][name].get(rule,{})
  row=dict(**meta,model=name,rule=rule,threshold=cut.get('threshold',''),auc=auc[name],ap=ap[name],
    **{k:float(a[j])for k,a in metrics.items()})
  if rule=='archive':
   target=reference[(DATA[tag],name)]
   assert int(target['Pairs'])==len(y)
   for field,k in [('AUROC','auc'),('AUPRC','ap'),('Precision','precision'),('Recall','recall'),('MCC','mcc'),('Threshold','threshold')]:
    assert abs(float(target[field])-row[k])<1.e-10,(tag,name,k,target[field],row[k])
  rows.append(row)
 tables['results'].extend(rows)
 print('reproduced',tag,len(y),'three rows',flush=True)
 if check_only:return
 rng=np.random.default_rng(271226)
 dr=bootstrap(flags,y,drug,rng);tr=bootstrap(flags,y,t,rng)
 for i,(name,rule)in enumerate(keys):
  if name!='AIGIS':continue
  for rival in MODELS[:2]:
   for policy in ([rule,'archive'] if rule=='margin'else [rule]):
    j=keys.index((rival,policy))
    a=rows[i];b=rows[j]
    res=dict(**meta,rule=rule,competitor=rival,rival_rule=policy,added=a['tp']-b['tp'],
      false_change=a['fp']-b['fp'],precision=a['precision'],recall=a['recall'],ref_precision=b['precision'],ref_recall=b['recall'])
    for col,m in enumerate(['precision','recall']):
     delta=a[m]-b[m];res['delta_'+m]=delta
     d=np.nanquantile(dr[:,i,col]-dr[:,j,col],[.025,.975])
     p=np.nanquantile(tr[:,i,col]-tr[:,j,col],[.025,.975])
     res[m+'_d_lo'],res[m+'_d_hi']=d
     res[m+'_p_lo'],res[m+'_p_hi']=p
     res[m+'_low']=min(d[0],p[0]);res[m+'_high']=max(d[1],p[1])
    res['dominates']=int(min(res['delta_precision'],res['delta_recall'])>1.e-12)
    res['dominates_bounds']=int(min(res['precision_low'],res['recall_low'])>0.)
    tables['pairwise'].append(res)
 return dict(labels=source,items=meta)
def main():
 import sys
 assert sha(VALID)==LOCKED
 s=get(VALID)
 assert s['code']==sha(HERE/'pair_threshold19.py')and s['plan']==sha(HERE/'PAIR_POINTS.md') and s['archive']==sha(D/'selected.json')
 assert sha(S01)=='8729e8250eaa83f5a06d08d34183e2484556298ff170df7d45cf19c2f9489064'
 with S01.open()as f:expected={(r['Task'],r['Model']):r for r in csv.DictReader(f,delimiter='\t')}
 assert len(expected)==15
 tables=dict(results=[],pairwise=[])
 with threadpool_limits(limits=2,user_api='blas'):
  meta={tag:examine(tag,s['selectors'][tag],expected,tables,'--check'in sys.argv)for tag in DATA}
 if '--check'in sys.argv:return
 for f,r in tables.items():table(OUT/(f+'.tsv'),r)
 publish(OUT/'replay.json',dict(source=meta,lock=LOCKED,check=sha(S01),results={f:sha(OUT/(f+'.tsv'))for f in tables},script=sha(Path(__file__))))
 print('Historical metrics verified',len(expected)*6,'fixed points',len(tables['results']),'contrasts',len(tables['pairwise']))
if __name__=='__main__':main()
