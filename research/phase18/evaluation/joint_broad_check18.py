"""Compare a broad Joint deployment against the locally sealed 100-row trace.

All expected molecules and predictions stay outside the deployment package.
Ranks, role flags, peer identities and evidence values are checked separately.
"""
from pathlib import Path
import argparse,json,math
from broad_cases18 import T,H,load,sha,dump
DEST=T/'broad_joint'
def verify(rows):
 if not isinstance(rows,list)or not rows:raise ValueError('Expected a JSON list of Joint Prediction rows')
 key=rows[0]['baseline']+'_'+rows[0]['strategy']
 receipt=load(DEST/'validation.json')
 available=receipt['raw']['result']
 if key not in available:raise ValueError('No precomputed trace for '+key)
 expected=DEST/('trace_'+key+'.json')
 assert sha(expected)==available[key]['trace']
 target=load(expected)
 answer={k['query_id']:k for k in rows}
 assert len(target)==len(rows)==len(answer)==100
 assert set(answer)==set(k['query_id']for k in target)
 status=dict(method=key,records=100,independent_positions=0,ranked_positions=0,peers=0,values=0,flags=0,
         max_error=0.,expected=sha(expected),upstream=receipt['raw']['raw'],scorer=sorted(set(str(k.get('upstream',''))for k in rows)))
 def walk(path,a,b):
  if isinstance(a,dict):
   for k,v in a.items():walk(path+'.'+k,v,b[k])
  elif isinstance(a,list):
   assert len(a)==len(b),path
   for i,(x,y)in enumerate(zip(a,b)):walk(path+f'[{i}]',x,y)
  elif isinstance(a,float):
   h=abs(a-float(b))
   assert math.isfinite(h)and h<=5.e-6,(path,a,b)
   status['max_error']=max(h,status['max_error'])
   status['values']+=1
  else:
   assert a==b and type(a)==type(b),(path,a,b)
   status['flags']+=1
 expected_names={f:sha(H/f)for f in ('joint_broad_service18.py','joint_broad_identity18.py')}
 for row in target:
  q=row['query_id'];observed=answer[q]
  walk(q,row,observed)
  if 'implementation'in observed:
   for key0,v in expected_names.items():assert observed['implementation'][key0]==v,(q,key0)
  status['peers']+=len(row['peers'])
  status['ranked_positions']+=len(row['order']);status['independent_positions']+=len(row['independent'])
 assert len(status['scorer'])==1
 return status
def check_file(path,result=None):
 obj=load(path)
 if isinstance(obj,dict):
  for k in ('answers','rows','results','predictions'):
   if k in obj:obj=obj[k];break
 status=verify(obj)
 status.update(file=sha(path),checker=sha(__file__))
 out=result or DEST/('comparison_'+status['file'][:12]+'.json')
 dump(out,status)
 print(status['method'],status['ranked_positions'],'rank positions',status['peers'],'peers',status['values'],
    'numeric fields checked','max error',status['max_error'],sha(out))
 return status
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('file',type=Path)
 p.add_argument('--output',type=Path)
 args=p.parse_args()
 check_file(args.file,args.output)
