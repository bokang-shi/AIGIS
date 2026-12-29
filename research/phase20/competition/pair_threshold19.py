"""Lock validation operating points before assessing previously reviewed public outcomes."""
from pathlib import Path
import numpy as np,csv,hashlib,json,os
HERE=Path(__file__).resolve().parent
R=Path(os.getenv('AIGIS_DATA',Path.home()/'Documents/Ballester-runtime/aigis'))
ROOT=R/'phase13_2026-12-18/competition'
D=ROOT/'outputs/cp'
OUT=R/'phase19_2026-12-26/results/competition/binary'
SRC=HERE.parents[1]/'phase13_2026-12-18/competition'
S01=SRC/'manuscript/tables/S01_pair_classification.tsv'
VALID=OUT/'validation.json'
DATA=dict(davis='DAVIS',binding='BindingDB',bio='BioSNAP',drug='Cold drug',protein='Cold protein')
FOLDERS=dict(davis='DAVIS',binding='BindingDB',drug='BIOSNAP/unseen_drug',protein='BIOSNAP/unseen_protein',bio='BIOSNAP/full_data')
MODELS=['ConPLex','Komet','AIGIS']
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(p.read_text())
def publish(f,value):
 f.parent.mkdir(exist_ok=True,parents=True)
 txt=json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n'
 if f.exists():assert f.read_text()==txt,f
 else:
  with f.open('x',newline='\n')as o:o.write(txt)
def table(p,rows):
 with p.open('w',encoding='utf8',newline='')as out:
  w=csv.DictWriter(out,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
  w.writeheader();w.writerows(rows)
def data(tag):
 files={}
 def read(f,keys):
  files[f.relative_to(ROOT).as_posix()]=sha(f)
  with np.load(f)as z:return {k:z[k]for k in keys}
 z=read(D/(tag+'.npz'),['tr','nv','y','drug','t','connect'])
 n,v=int(z['tr']),int(z['nv'])
 assert len(z['y'])==n+v
 y=z['y'][n:].astype(float);assert len(np.unique(y))==2 and np.isin(y,[0.,1.]).all()
 ref=D/'head'/tag/'final.npz'
 assert sha(ref)==get(D/'selected.json')['data'][tag]['hash']
 a=read(ref,['adaptive'])['adaptive']
 c=[read(D/'refit/contrast'/(tag+'_'+str(i))/'predictions.npz',['val','blind'])for i in range(5)]
 cc=np.mean(np.vstack([np.r_[x['val'],x['blind']]for x in c]),axis=0)
 km=read(D/'komet'/(tag+'_frozen.npz'),['score'])['score']
 assert km.shape==(3,len(a))
 k=km.mean(0)
 ok=read(D/'komet'/(tag+'_inputs.npz'),['x'])['x'].any(1)[z['drug'][n:n+v]]
 s=np.stack([cc,k,a],axis=1).astype(float)
 assert len(s)==len(z['drug'])-n and np.isfinite(s).all()
 return z,y,s,ok,files
def curve(y,p):
 # one valid point per observed threshold
 order=np.argsort(-p,kind='stable')
 end=np.r_[np.diff(p[order])!=0,True]
 tp=np.cumsum(y[order],dtype=float)[end];pp=np.flatnonzero(end)+1.
 num=float(y.sum());n=len(y)
 t=p[order][end]
 prec=tp/pp;rec=tp/num
 mcc=(tp*n-pp*num)/np.sqrt((pp*(n-pp)*num*(n-num)).clip(1.))
 return dict(threshold=t,precision=prec,recall=rec,mcc=mcc,
    F05=1.25*tp/(.25*num+pp),F1=2*tp/(num+pp),F2=5*tp/(4*num+pp))
def choose(tag):
 z,y,scores,readable,files=data(tag)
 v=len(y);s=scores[:v];points={}
 for j,m in enumerate(MODELS):
  ok=readable if m=='Komet'else np.ones(v,bool)
  original=curve(y[ok],s[ok,j]);sel=int(original['mcc'].argmax())
  points[m]=dict(archive={k:float(c[sel])for k,c in original.items()})
 goal={k:max(points[m]['archive'][k] for m in MODELS[:2])for k in ('precision','recall')}
 for j,m in enumerate(MODELS):
  c=curve(y,s[:,j])
  c['margin']=np.minimum(c['precision']-goal['precision'],c['recall']-goal['recall'])
  for key in ['mcc','F05','F1','F2','margin']:
   sel=int(c[key].argmax())
   points[m][key]={k:float(u[sel])for k,u in c.items()}
 return dict(points=points,goal=goal,training=int(z['tr']),validation=v,positive=int(y.sum()),readable=int(readable.sum()),
      budgets={str(w):min(1.,w*y.mean())for w in (.5,1.,1.5)},files=files)
def main():
 doc=dict(code=sha(Path(__file__)),plan=sha(HERE/'PAIR_POINTS.md'),archive=sha(D/'selected.json'),selectors={k:choose(k)for k in DATA})
 publish(VALID,doc)
 print('locked',sha(VALID))
 for tag,z in doc['selectors'].items():print(tag,z['positive'],z['validation'],z['readable'],round(z['points']['AIGIS']['margin']['margin'],4))
if __name__=='__main__':main()
