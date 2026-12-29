"""Check live JSON against previously sealed broad allocations without fitting.

With --allow-subset only the supplied IDs are checked. A partial pass never
counts as the full acceptance test. An input failure or mismatch exits nonzero.
"""
from broad_cases18 import *
import argparse

def ref():
 m=load(OUT/'expected.json')
 cases=load(OUT/'cases.json')
 assert m['axis']==AXIS and m['guard']==GUARD and m['inputs']==cases['inputs']==sha(OUT/'test.tsv')
 assert m['cases']==sha(OUT/'cases.json') and m['expected']==sha(OUT/'expected.npz')
 assert cases['ids']==sha(OUT/'cases.npz')
 roster=read(OUT/'cases.npz','panel','query_id','kind','origin')
 count=m['rows']
 assert count==100 and len(set(roster['query_id']))==count
 with np.load(OUT/'expected.npz',allow_pickle=False)as f:
  np.testing.assert_array_equal(f['query_id'],roster['query_id'])
  acc=f['acc'];assert hashlib.sha256(('\n'.join(acc)+'\n').encode()).hexdigest()==AXIS
  expected={k:f[k]for k in f.files if k not in ('query_id','acc')}
 assert len(expected)==20 and all(v.shape==(count,10)for v in expected.values())
 return m,roster,acc,expected

def predictions(file):
 try:
  rows=json.loads(file.read_text('utf-8-sig'))
 except json.JSONDecodeError:
  rows=[json.loads(line) for line in file.read_text('utf-8-sig').splitlines()if line.strip()]
 if isinstance(rows,dict):
  rows=rows.get('predictions',rows.get('rows',rows.get('results',[rows])))
 if not isinstance(rows,list)or not all(isinstance(r,dict)for r in rows):raise ValueError('Expected a JSON list of predictions')
 return rows
def check(rows,allow_subset=False):
 meta,roster,acc,expected=ref()
 table={q:i for i,q in enumerate(roster['query_id'])}
 by_acc={a:i for i,a in enumerate(acc)}
 names=list(expected)
 row_count=len(rows);used=set()
 errors=[];deltas=[];repeat=[];copies={}
 summary={k:dict(positions=0,different=0,changed_orders=0,first=0,substitutions=0,missing=0)for k in names}
 details={p:dict(rows=0,changes=0,changed_orders=0,fallback=0)for p in PANELS}
 strata={};changed=set();policies={};signatures=set()
 def fail(query,issue):errors.append(dict(query_id=query,error=issue))
 for row in rows:
  q=row.get('query_id')
  if not isinstance(q,str)or q not in table:fail(str(q),'unexpected query ID');continue
  if q in used:fail(q,'duplicate query ID');continue
  used.add(q)
  i=table[q];panel=str(roster['panel'][i]);kind=str(roster['kind'][i]);origin=int(roster['origin'][i])
  piece=details[panel];piece['rows']+=1
  strata[kind]=strata.get(kind,0)+1
  screen=row.get('structural_screen')
  if not isinstance(screen,dict):screen={};fail(q,'structural_screen absent')
  if screen.get('eligible')is not True or screen.get('temporal_eligible')is not True:
   fail(q,'structural or temporal fallback');piece['fallback']+=1
  selected=screen.get('selected')
  if selected is not None:
   if selected not in names:fail(q,'selected route outside broad policy')
   policies[str(selected)]=policies.get(str(selected),0)+1
  if row.get('scorer'):signatures.add(str(row['scorer']))
  inputs=row.get('allocation',{}).get('alternatives',{})
  if not isinstance(inputs,dict):inputs={};fail(q,'alternatives absent')
  code=panel,origin
  if code in copies:
   query,ref0=copies[code]
   wrong=[k for k in names if ref0.get(k)!=inputs.get(k)]
   repeat.append(dict(first=query,second=q,differences=wrong))
   if wrong:fail(q,'repeat predictions disagree')
  else:copies[code]=q,inputs
  if selected and selected in inputs and 'ranked'in row:
   if [x['uniprot']for x in row['ranked']]!=inputs[selected]:fail(q,'reported top ten disagree with selected policy')
  for key,y in expected.items():
   a=inputs.get(key)
   stat=summary[key]
   if not isinstance(a,list)or len(a)!=10 or any(not isinstance(t,str)or t not in by_acc for t in a)or len(set(a))!=10:
    fail(q,'missing, repeated, or invalid accession in '+key);stat['missing']+=1;continue
   stat['positions']+=10
   v=np.array([by_acc[t]for t in a],dtype='i4')
   wrong=np.flatnonzero(v!=y[i])
   if len(wrong):
    changed.add(q)
    stat['different']+=len(wrong);stat['changed_orders']+=1;stat['first']+=int(0 in wrong)
    piece['changes']+=len(wrong);piece['changed_orders']+=1
    stat['substitutions']+=len(set(v)-set(y[i]))
    for j in wrong:
     deltas.append(dict(query_id=q,panel=panel,reason=kind,method=key,rank=int(j)+1,
        expected=str(acc[y[i,j]]),received=a[j],swap_only=set(v)==set(y[i])))
 missing=sorted(set(table)-used)
 if missing and not allow_subset:fail('*',str(len(missing))+' fixture rows missing')
 if not rows:fail('*','no input rows')
 total=sum(s['positions']for s in summary.values())
 if total!=len(used)*len(names)*10:fail('*','incomplete policy coverage')
 if len(signatures)>1:fail('*','multiple live scorer digests in this check')
 complete=not missing and len(rows)==meta['rows']and len(repeat)==4 and total==meta['cells']
 if not allow_subset and not complete:fail('*','incomplete acceptance')
 ok=not errors and not deltas
 report=dict(status=('passed'if complete else'partial pass')if ok else'failed',
    success=ok,complete=complete,rows=row_count,requested=len(table),seen=len(used),missing=missing,positions=total,
    differences=len(deltas),mismatched_rows=len(changed),different_queries=sorted(changed),checks=summary,
    panels=details,cases=strata,duplicates=repeat,selections=policies,scorers=sorted(signatures),errors=errors,
    expected=meta['expected'],fixture=meta['inputs'],code=sha(__file__),manifest=sha(OUT/'expected.json'))
 return report,deltas
def main():
 p=argparse.ArgumentParser()
 p.add_argument('inputs',type=Path,nargs='+',help='one JSON list or a collection of disjoint shards')
 p.add_argument('--allow-subset',action='store_true')
 p.add_argument('--output',type=Path)
 args=p.parse_args()
 rows=[row for path in args.inputs for row in predictions(path)]
 report,deltas=check(rows,args.allow_subset)
 report['source']=[sha(f)for f in args.inputs]
 default=OUT/('comparison_'+hashlib.sha256(''.join(report['source']).encode()).hexdigest()[:12]+'.json')
 file=args.output or default
 file.parent.mkdir(parents=True,exist_ok=True)
 if deltas:
  detail=file.with_suffix('.tsv')
  with detail.open('w',encoding='utf-8',newline='')as f:
   w=csv.DictWriter(f,fieldnames=deltas[0].keys(),delimiter='\t',lineterminator='\n')
   w.writeheader();w.writerows(deltas)
  report['delta_table']=sha(detail)
 dump(file,report)
 print(report['status'],report['seen'],'rows',report['positions'],'positions',report['differences'],'differences,',
       len(report['errors']),'errors',file)
 if not report['success']:
  print('issues',report['errors'][:2],deltas[:2]);raise SystemExit(1)
if __name__=='__main__':main()
