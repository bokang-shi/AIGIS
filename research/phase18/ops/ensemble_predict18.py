"""AIGIS Phase XVIII optional experiment. Input is a TSV of standardized parent molecules."""
from pathlib import Path
import argparse,json,hashlib,sys,os
ROOT=Path(__file__).resolve().parent
BASE='1d73cd26a17491961882a91179fb622ac60c8e43cf0094f14be78f75ddd471da'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(test,reason):
 if not test:raise ValueError(reason)
def validate(expected):
 pin=sha(ROOT/'manifest.json')
 guard(pin==expected and ROOT.name=='ensemble-'+pin[:16],'Select an intact research release')
 info=json.loads((ROOT/'manifest.json').read_text('utf8'))
 guard(info['parent']==BASE,'Wrong upstream manifest')
 for name,code in info['files'].items():
  p=(ROOT/name).resolve()
  guard(p.is_relative_to(ROOT)and sha(p)==code,'Damaged prediction component '+name)
 folder=ROOT.parent/('research-'+BASE[:16])
 guard(sha(folder/'manifest.json')==BASE,'Research package differs')
 old=json.loads((folder/'manifest.json').read_text('utf8'))
 guard(sha(folder/'predict.py')==old['files']['predict.py'],'Upstream code differs')
 sys.path.insert(0,str(folder))
 import predict
 guard(Path(predict.__file__).resolve()==folder/'predict.py','Unexpected upstream import')
 predict.validate(BASE)
 return predict,info
def build(expected,threads):
 entry,info=validate(expected)
 parent=entry.Session(BASE,threads)
 sys.path.insert(0,str(ROOT))
 from ensemble_service18 import Ensemble
 for k,s in info['files'].items():
  if k.endswith('.py')and k!='run.py':
   mod=Path(k).stem
   guard(mod in sys.modules and sha(Path(sys.modules[mod].__file__))==s,'Unexpected query code '+k)
 return Ensemble(parent,ROOT/'models',expected)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--expected',required=True);p.add_argument('--threads',type=int,choices=range(1,9),default=4)
 p.add_argument('--check',action='store_true')
 for key in ('input','output','reference'):p.add_argument('--'+key,type=Path)
 p.add_argument('--anchor',choices=('protected','explore','agreement','broad_spare'))
 p.add_argument('--policy')
 args=p.parse_args()
 if args.check:
  _,info=validate(args.expected)
  print(json.dumps(info,sort_keys=True));return
 if not all((args.input,args.output,args.anchor,args.policy)):p.error('Choose anchor, policy, input and output')
 mode='Independent Prediction'if args.anchor in ('protected','explore')else'Joint Prediction'
 if args.reference and mode=='Independent Prediction':p.error('References require Joint Prediction')
 if args.output.exists()or args.output.resolve().is_relative_to(ROOT.parent):p.error('Use a new output outside the release tree')
 app=build(args.expected,args.threads)
 reader=app.parent.reader
 inputs=reader(args.input);refs=reader(args.reference)if args.reference else None
 result=app.predict(inputs,anchor=args.anchor,policy=args.policy,reference=refs)
 guard([r['query_id']for r in result]==[s[0]for s in inputs],'Query identity changed')
 doc=dict(release=args.expected,parent=BASE,architecture='1.0',development=True,history_until=2023,
     mode=mode,anchor=args.anchor,policy=args.policy,catalogue=20429,job=os.environ.get('PBS_JOBID'),
     input_sha256=sha(args.input),reference_sha256=sha(args.reference)if refs is not None else None,results=result)
 body=json.dumps(doc,indent=1,ensure_ascii=True,allow_nan=False)+'\n'
 args.output.parent.mkdir(exist_ok=True,parents=True)
 with args.output.open('x',encoding='utf8')as f:f.write(body)
 print(json.dumps(dict(mode=mode,queries=len(result),output=str(args.output),sha256=sha(args.output))))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Use normal Python mode with checks enabled')
 main()
