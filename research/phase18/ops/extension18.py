"""Optional historical normalisation for the signed 20,429-target Joint Prediction package."""
import importlib.util,argparse
from pathlib import Path
# Keep the deployment IO helpers in a private module. The guarded parent
# must import its own signed copy of paths18 without inheriting the caller's.
def _io():
 spec=importlib.util.spec_from_file_location('fixed_extension_io18',Path(__file__).resolve().parents[1]/'engine/paths18.py')
 obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
 return obj
_sidecar=_io()
LOCAL,SCOPE,TH=_sidecar.LOCAL,_sidecar.SCOPE,_sidecar.TH
R,O,J,F=_sidecar.R,_sidecar.O,_sidecar.J,_sidecar.F
sha,read,load,write,done,verified,stamp=_sidecar.sha,_sidecar.read,_sidecar.load,_sidecar.write,_sidecar.done,_sidecar.verified,_sidecar.stamp
import os,json,numpy as np,sys
if 'paths18' in sys.modules:raise RuntimeError('Start with a clean interpreter')
from copy import copy
PLACE=Path(__file__).resolve().parent
PACKAGE='af5af7fab2f44bfee767ef3363b19d0bdca33d294c16fc80f1475f56a5d2262c'
RUNTIME='3876f276998746d30f70a103964d715934e3f35a0b12616cc386d2f7255625c4'
PRIOR='ad60df0e0129fdc20c56c571f573a864ad6ff8562c227bc7010be1eb6ff55079'
SMOKE=('53c2d6eb3f674f29d0e67c32d31c134565a01d4386e2d88a506632093c98c9c9',
       'fce81512515fe3487da0bd954137ce1c5435f9c55142b270f252c0a0d3a7cf07')
ANCHOR='broad_spare'
POLICY='peers_deadline'
def check(ok,msg):
 if not ok:raise ValueError(msg)
def build():
 check(not LOCAL and SCOPE=='publication'and __debug__,'Use the signed private PBS job')
 src=R/'publication/bundles'/('ensemble-'+PACKAGE[:16])/'run.py'
 check(sha(src)==RUNTIME and sha(src.with_name('manifest.json'))==PACKAGE,'Upstream release')
 p=O/'library_response/fixed_comparison/prior.npz'
 check(sha(p)==PRIOR,'Historical background')
 spec=importlib.util.spec_from_file_location('guarded_parent18',src)
 kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
 app=kernel.build(PACKAGE,TH)
 pins=load(PLACE/'extension18.json')
 sys.path.append(str(PLACE.parent/'evaluation'))
 for name,expected in pins.items():
  mod=importlib.import_module(name)
  check(sha(Path(mod.__file__))==expected,'Invalid joint component '+name)
 engine=sys.modules['joint_fixed_vote18']
 prior=engine.prepared(read(p),app.known)
 return app,engine,prior
class Adjusted:
 def __init__(self,service,api,prior):
  self.service=service;self.api=api;self.prior=prior
 def __getattr__(self,name):return getattr(self.service,name)
 def analyze(self,batch,reference=None):
  return self.api.analyze(self.service,batch,self.prior,reference=reference,option='historical')
def predict(ready,inputs,reference=None,smoke=False):
 source,module,prior=ready
 p=source.library(inputs)
 ref=None if reference is None else source.library(reference)
 # Only this call sees the historical policy. Molecular preparation and
 # direct scores always run through the original checked package.
 app=copy(source);app.parent=copy(source.parent)
 service=source.parent.service
 app.parent.service=Adjusted(service,module,prior)
 book=app.forecast(p,reference=ref,independent=False)
 data=app.deliver(p,book,ANCHOR,POLICY)
 check([r['query_id']for r in data]==[s[0]for s in inputs],'Identity order')
 for r in data:
  check(len(r['order'])==len(set(r['order']))==10,'Target count')
  check([v['uniprot'] for v in r['ranked']]==r['order'],'Target order')
 check(source.parent.service is service,'Parent altered')
 if not smoke:return data
 old=source.forecast(p,reference=ref,independent=False)
 original=source.deliver(p,old,ANCHOR,POLICY)
 for m in ('agreement','broad_spare'):
  h=app.known
  for kind in ('base',POLICY):
   x=old[0][m][kind];y=book[0][m][kind]
   check(np.array_equal(h[x],h[y])and np.array_equal(x[h[x]],y[h[y]]),'Direct drift')
 return data,original
def main():
 args=argparse.ArgumentParser(description=__doc__)
 for k in ('input','output','reference'):args.add_argument('--'+k,type=Path)
 args.add_argument('--smoke',action='store_true')
 opt=args.parse_args()
 if opt.smoke:
  src=R/'workstation/ops'
  ix=[src/'related8.tsv',src/'scope33.tsv']
  check(tuple(sha(x)for x in ix)==SMOKE,'Test inputs')
  tag='historical_stable'
  if (J/(tag+'.json')).exists():verified(tag);return
  ready=build()
  tested=[]
  for p in ix:
   items=ready[0].parent.reader(p)
   tested.append(predict(ready,items,smoke=True))
   stamp('tested',len(items))
  def common(k):
   old,new=(test[k]for test in tested)
   lookup={x['query_id']:x for x in new}
   pair=lambda r:lookup[r['query_id']]
   changed=sum(x!=y for r in old for x,y in zip(r['order'],pair(r)['order']))
   replaced=sum(len(set(r['order'])-set(pair(r)['order']))for r in old)
   return dict(queries=len(old),changed=changed,replaced=replaced,trust=sum(r['trust']>0 for r in old))
 check_out=R/'private-results'
 if opt.smoke:
  history,original=common(0),common(1)
  check(history==dict(queries=8,changed=0,replaced=0,trust=8),'Stability check')
  check(original==dict(queries=8,changed=20,replaced=2,trust=8),'Original baseline')
  p=F/'examples/historical_stable.json'
  write(p,dict(historical=history,original=original,checks=tested))
  done(tag,[p],package=PACKAGE,prior=PRIOR,inputs=SMOKE,source=sha(Path(__file__)),historical=history,original=original)
  return
 check(opt.input and opt.input.is_file()and opt.output,'Supply a TSV and new output path')
 dest=opt.output
 check(dest.is_absolute()and dest.resolve().parent==check_out and not dest.exists()and dest.suffix=='.json','Use a new private-results file')
 ready=build();reader=ready[0].parent.reader
 items=reader(opt.input);ref=None if opt.reference is None else reader(opt.reference)
 rows=predict(ready,items,ref)
 body=dict(release=os.environ['REL'],policy=POLICY,mode='Joint Prediction',anchor=ANCHOR,history_until=2023,
     architecture='1.0',development=True,catalogue=20429,job=os.getenv('PBS_JOBID'),source=sha(Path(__file__)),
     reference_sha256=sha(opt.reference)if ref is not None else None,input_sha256=sha(opt.input),
     parent=PACKAGE,background='historical',prior_sha256=PRIOR,results=rows)
 payload=json.dumps(body,ensure_ascii=True,indent=1,allow_nan=False)+'\n'
 check_out.mkdir(exist_ok=True)
 with dest.open('x',encoding='utf8')as f:f.write(payload)
 stamp('SAVED',len(rows),sha(dest))
if __name__=='__main__':main()
