"""Through-2024 Independent Prediction. Private optional extension of the signed union package."""
import sys,os,hashlib,json,time,importlib.util,argparse
from pathlib import Path
import numpy as np
from portable18 import Updated,require,checksum
PACK='cd37f1473a43afb06c1acbc8e0e0a0d8208657df67ab26e866760259441c0f1e'
PARENT='7fbe04baa7d21cda6d777bb1aac958106d0761c2ea60fb30a82209e81e9826e2'
PREDICT='b3cb63d006d86a22877f466d055e95b54f809a6a8dab727ed642f502cad86da2'
TEST='361eead9de69d4f970f1e92390134c6fdef1c26cba638e0d2282de5e7e10405c'
RECEIPT='8624baca5b4ad0b55f88e7a1056862e198a3780e80aff6c867c4c33c47ca344b'
CHOICE='updated_challenger'
def build(root,folder,threads):
 require(__debug__ and os.getenv('AIGIS_X18_SCOPE')=='publication','Private development environment required')
 require('paths18'not in sys.modules,'Use a clean process')
 src=root/'publication/bundles'/('ensemble-'+PARENT[:16])/'run.py'
 require(checksum(src)==PREDICT and checksum(src.with_name('manifest.json'))==PARENT,'Unrecognized parent')
 spec=importlib.util.spec_from_file_location('verified_union18',src)
 call=importlib.util.module_from_spec(spec);spec.loader.exec_module(call)
 app=call.build(PARENT,threads)
 print('parent loaded',PARENT,flush=True)
 adapter=Updated(folder,PACK,backend='cpu')
 require(np.array_equal(app.known,adapter.known),'Mismatched through-2023 support')
 return app,adapter
def views(app,p,old):
 import union_delivery18 as union
 import series_rare_api18 as rare
 x=p['competition'];bank=np.column_stack([x[k]for k in ('refine','strict','supplement')])
 eligible=p['panel'].compatible
 full=eligible[bank.clip(min=0)]&(bank>=0)
 direct=union._union(bank,union._distinct(bank),eligible,x['refine'],x['strict'],x['supplement'],full)
 factors=app.heads.project(*p['chem'])
 extra=rare.predict(x['queue'],~app.known,factors,x['shared'],x['standard'],app.rarity)['local_deadline']
 z=old[0]
 return np.stack((z['protected']['union_balanced'],direct,extra,z['explore']['strict_local_deadline'],
                  z['protected']['full_local_deadline']),axis=1)
def apply(app,adapter,items,gold=None):
 p=app.library(items)
 old=app.forecast(p,reference=False,independent=True)
 parent=app.deliver(p,old,'protected','union_balanced')
 slots=p['batch']['position']
 for row in parent:row['refresh_eligible']=False
 checks={}
 def match(k,z):
  if gold is None:return
  a=gold[k]
  require(a.shape==z.shape,'Reference shape '+k)
  miss=int((a!=z).sum())
  print('parity',k,z.size,miss,flush=True)
  require(miss==0,'Raw mismatch '+k)
  checks[k]=int(z.size)
 if gold is not None:
  match('keys',np.asarray([q[0]for q in items]))
  require(slots==list(range(len(gold['keys']))),'Unexpected input qualification')
 if slots:
  view=views(app,p,old)
  entries,packed,keys,neutral=p['batch']['entries']
  match('packed',packed);match('conn',keys);match('neutral',neutral);match('base',view)
  y,free,blocked,detail=adapter.predict(view,packed,keys,neutral)
  match('correct',y);match('unprotected',free)
  if gold is not None:require(not blocked.any(),'Unexpected registration overlap')
  values,obs,trace=old;options=values['protected']
  current={**values,'protected':{**options,'union_balanced':y}}
  rows=app.deliver(p,(current,obs,trace),'protected','union_balanced')
  acc=app.parent.service.acc
  for j,i in enumerate(slots):
   prior=parent[i]
   if blocked[j].any():
    prior['refresh_veto']=blocked[j].tolist()
    continue
   row=rows[i]
   require(row['order']==acc[y[j]].tolist(),'Delivered identities')
   row['options']=dict(prior['options'])
   row['options'][CHOICE]=row['order'];row['refresh_eligible']=True
   row['previous']=prior['order'];row['recent_candidates']=detail[j]
   row['new_protection']=bool(y[j,0]!=free[j,0])
   for k,rec in enumerate(row['ranked']):
    idx=rec['reviewed_index'];require(idx==y[j,k] and acc[idx]==rec['uniprot'],'Axis mapping')
    rec['registered_in_2024']=bool(adapter.seen[idx])
    rec['prior_position']=row['previous'].index(rec['uniprot'])+1 if rec['uniprot']in row['previous']else None
   parent[i]=row
 for (q,_),entry in zip(items,parent,strict=True):
  require(entry['query_id']==q and len(entry['order'])==len(set(entry['order']))==10,'Output integrity')
  require([r['uniprot']for r in entry['ranked']]==entry['order'],'Rank metadata')
 if gold is not None:
  match('correct',np.array([[r['reviewed_index']for r in row['ranked']]for row in parent]))
  checks['delivery']=int(len(parent)*10)
 return parent,checks
def main():
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('--smoke',action='store_true')
 cli.add_argument('--input',type=Path);cli.add_argument('--output',type=Path)
 args=cli.parse_args()
 root=Path(os.environ['RUN']);folder=root/'workstation/renewal'
 t=time.time();name='renewal_raw'
 if args.smoke:
  source=folder/'fixture.tsv';check=folder/'proof.npz'
  require(checksum(source)==TEST and checksum(check)==RECEIPT,'Reference input mismatch')
  with np.load(check,allow_pickle=False)as r:gold=dict(r)
  dest=root/'publication/reports/examples'/('refresh_'+os.environ['REL']+'.json')
 else:
  dest=args.output;source=args.input;gold=None
  require(source is not None and source.is_file()and dest is not None and dest.is_absolute()and
     dest.resolve().parent==root/'private-results'and dest.suffix=='.json','Use a new private-results JSON and absolute input path')
 require(not dest.exists(),'Output already present')
 app,adapter=build(root,folder,int(os.environ.get('THREADS',4)))
 items=app.parent.reader(source)
 rows,checks=apply(app,adapter,items,gold)
 data=dict(architecture='1.0',catalogue=20429,mode='Independent Prediction',policy=CHOICE,input_sha256=checksum(source),
   parent=PARENT,pack=PACK,release=os.environ['REL'],origin=checksum(Path(__file__)),job=os.environ['PBS_JOBID'],
   evidence_until=2024,development=True,seconds=time.time()-t,rows=len(rows),eligible=sum(int(r['refresh_eligible'])for r in rows),
   checks=checks,previous_system='through 2023',results=rows)
 payload=json.dumps(data,allow_nan=False,ensure_ascii=True,indent=1)+'\n'
 dest.parent.mkdir(exist_ok=True,parents=True)
 with dest.open('x',encoding='utf8')as out:out.write(payload)
 print('written',dest,len(rows),checks,checksum(dest),flush=True)
 if args.smoke:
  journal=root/'publication/journal'/(name+'_'+os.environ['REL']+'.json')
  proof={k:v for k,v in data.items()if k!='results'};proof['files']={str(dest.relative_to(root)):checksum(dest)}
  proof['utc']=time.strftime('%FT%TZ',time.gmtime())
  with journal.open('x',encoding='utf8')as out:json.dump(proof,out,indent=1,sort_keys=True)
if __name__=='__main__':main()
