"""Check fresh scoring against the 24 locked software fixtures.

CPU mode uses stored primary slate and panel evidence, then reruns all
three searches, trained correction models, pair solve, review and donor
admission. GPU mode re-encodes raw queries, regenerating that upstream
slate, review and dose evidence as well.
"""
from bench import *
from types import SimpleNamespace
from position_live18 import Candidate,OriginalCandidate
from position_assemble18 import REF,FOLDER,DATA,directory
import position_memory18 as pm
import features
from recognition18 import Decision
from live_inputs18 import PANEL0_SHA
from live18 import solve
from aigis.phase17.calibration import select
from aigis.phase17 import competition,refinement
import torch,gc
CASE='f1307e588a15141bb1828313a5fbb54a2a81dc31a70ca483abb8678edb14700a'
NATIVE='8fe38b10ce9071631b60b5fa96d13fd22f2c9158e1a29c7bd6ce27bf22ae826e'
HISTORY='af03010a53966332e8de3a249b41013e768351ea25125a248fbf8e047a169789'
SCORE='aac6555922b53e7e34a1889aff83751e3cf8776d1857e1663ce91a76ed31ce18'
REVIEW='14f89b6b107e3ba56bf3a58afeb9a670d633cb86b6c44e073f4b9a8b4a39ce39'
DOSE='b4630a9cf2023bca3a835b25f08c7039be6b8102b18eb14c72bbade52470c929'
DEVELOP='4417ff744e955ff87bdcc1278ba3712f1523ce21fb6edd11b6dbf36d0a8bca59'
CONTROLS='5946058b6ec193a89040b39fa37f39f6ac899704dea95d1584520c9cdfd82b25'
MEMORY=['eea21713156d3604b73cf5b9b0acba255fefb1008d8004d19bc81496a5a700d5','7ec268f88dd7eac63b2c8d4e4d9a0c91b58c1bba4aa4417305d61dffaa939e26']
METHODS=('consensus','ordering','enter','balanced','screen')
def checked(f,pin):
 assert sha(f)==pin, str(f)
 return f
def fixture():
 f=checked(FOLDER/'recognition_cases.npz'if ON_CX3 else MODELS/'recognition_cases.npz',CASE)
 z=read(f)
 assert len(z['rows'])==24 and str(z['scope'])=='original_cp_fold0_replay'
 return z
def arguments():
 a=json.loads((REPORT/'spatial_repaired.json').read_text())
 verification=json.loads((REPORT/'spatial_service_check.json').read_text())
 assert verification['files_manifest']==a['files']['manifest.json']and verification['single_and_reversed_exact']
 b=json.loads((REPORT/'position_assemble_0.json').read_text())
 root=MODELS/'spatial/service_v2'
 return dict(inputs=FOLDER,assets=Path(os.environ['WORK'])/'resources',resources=DATA,spatial=root,
    spatial_digest=a['files']['manifest.json'],memory=directory(0),memory_digest=b['files']['memory.json'],threads=THREADS)
def archive(q):
 data=read(checked(REF,DEVELOP),'fold','packed','graph','language')
 assert np.all(data['fold'][q]==0)
 z=read(checked(FOLDER/'scores.npz',SCORE),'ids','priority','boost','entry','challenge')
 z={k:v[q]for k,v in z.items()}
 model=read(checked(features.nested_source(6,0),NATIVE),'query','ids','x','names')
 row=np.searchsorted(model['query'],q);np.testing.assert_array_equal(model['query'][row],q)
 ids=model['ids'][row];np.testing.assert_array_equal(ids,z['ids'])
 columns={key:val[row]for key,val in zip(model['names'],model['x'],strict=True)}
 slate=SimpleNamespace(ids=ids,field=columns.__getitem__)
 names=features.HISTORY+['source']
 h=read(checked(features.HIST,HISTORY),'q','t','article',*names)
 assert np.all(np.diff(h['q'])>=0)
 ranges=np.searchsorted(h['q'],q);size=np.searchsorted(h['q'],q,side='right')-ranges
 positions=np.concatenate([np.arange(first,first+n)for first,n in zip(ranges,size,strict=True)])
 batch=SimpleNamespace(fp=data['packed'][q],q=np.repeat(np.arange(len(q)),size),t=h['t'][positions],article=h['article'][q],
    raw={name:h[name][positions]for name in names})
 with np.load(checked(FOLDER/'review_scores.npz',REVIEW),allow_pickle=False)as f:
  full={key:f[key][q]if key!='eligible'else f[key]for key in f.files}
 direct=('eligible','ids','full_ids','similarity')
 arrays={key:full[key]for key in direct}
 for name in ('adapted','full','fusion','pairs'):
  arrays[name]={key[len(name)+1:]:v for key,v in full.items()if key.startswith(name+'_')and key not in direct}
 e=refinement.Evidence.from_scores(**arrays)
 ctx=SimpleNamespace(slate=slate,batch=batch,entry=z['entry'],priority=z['priority']+z['boost'],challenge=z['challenge'],evidence=e)
 return ctx,data['graph'][q],data['language'][q]
def pairwise(q,ids):
 p=read(checked(FOLDER/'rank_packet.npz',DOSE),'index','value')
 loc,col=np.divmod(p['index'],2556)
 full=np.zeros((N,2556),'f')
 full[loc,col]=p['value'];x=full[q].copy();del full
 left,right=np.triu_indices(10,1)
 def vote(chosen):
  match=chosen[:,:,None]==ids[:,None,:]
  assert (match.sum(2)==1).all()
  slots=match.argmax(2)
  i=slots[:,left];j=slots[:,right];low=np.minimum(i,j)
  item=low*(143-low)//2+abs(j-i)-1
  return (take(x,item)*np.sign(j-i)).astype('f')
 return vote
def controls(ex):
 q=ex['rows'];ctx,g,l=archive(q)
 vote=pairwise(q,ctx.slate.ids)
 np.testing.assert_array_equal(ctx.slate.ids,ex['native'])
 np.testing.assert_array_equal(ctx.batch.fp,ex['packed'])
 native=Decision(ctx.slate.ids,ctx.entry,ctx.priority,ctx.challenge,None,None)
 standard=native.finish(select=select,pairwise=vote,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
 np.testing.assert_array_equal(standard['before_review'],ex['legacy'])
 np.testing.assert_array_equal(standard['reviewed'],ex['review'])
 return ctx,g,l,vote
def agreement(x,y):
 exact=(x==y)
 return dict(exact_rows=int(exact.all(1).sum()),positions=int(exact.sum()),entries=int(exact.size),
      same_set=int(np.all(np.sort(x,1)==np.sort(y,1),axis=1).sum()))
def compare(ex,out):
 q=ex['rows']
 order0=checked(OUT/'spatial/portable_decisions.npz',CONTROLS)
 order=read(order0,*['combined__'+name for name in METHODS])
 reference={name:order['combined__'+name][q]for name in METHODS}
 reference['chemistry']=ex['corrected']
 rows={name:agreement(v,out.orders[name])for name,v in reference.items()}
 note=out.memory;baseline={};src=None
 for seed,h in zip(pm.SEEDS,MEMORY,strict=True):
  f=checked(FOLDER/'memory'/f'memory_full_0_{seed}.npz',h)
  a=read(f);ix=np.searchsorted(a['q'],q)
  np.testing.assert_array_equal(a['q'][ix],q)
  if src is None:src=a['src'][ix];ids=a['ids'][ix]
  np.testing.assert_array_equal(src,a['src'][ix]);np.testing.assert_array_equal(ids,a['ids'][ix])
  assert tuple(a['tasks'])==pm.ROLES
  i,j=np.where(a['ids']>=0)
  for col,k in enumerate(pm.ROLES):
   value=np.zeros_like(a['ids'],'f');value[i,j]=a['prediction'][:,col]
   baseline[k]=baseline.get(k,0.)+value[ix]/len(pm.SEEDS)
 old=pm.exchange(ids,src,baseline,reference['consensus'],read(FOLDER/'review_scores.npz','eligible')['eligible'])
 for k,v in old.items():np.testing.assert_array_equal(v,reference[k])
 same=(ids==note.ids)&(ids>=0)
 def errors(x,y):
  v=abs(x[same]-y[same]);return dict(matched=len(v),changed=int((v>0).sum()),maximum=float(v.max()),
      q90=float(np.quantile(v,.9)),mean=float(v.mean()))
 return dict(final=rows,positions=agreement(ids,note.ids),source=agreement(src,note.source),
      values={k:errors(v,note.scores[k])for k,v in baseline.items()},
      changed={k:int((v!=out.orders['consensus']).any(1).sum())for k,v in out.orders.items()},
      unindexed={k:int(v.sum())for k,v in note.unindexed.items()},active_geometry=int((out.status==1).sum()),
      software_controls_verified=True)
def cpu(ex,cfg,progress):
 ctx,g,l,vote=controls(ex);progress('archived native fixtures')
 engine=Candidate(fold=0,device='cpu',**cfg);progress('registered references')
 result=engine.apply(ex['smiles'].tolist(),ctx,g,l,vote,progress=progress)
 return result,dict(legacy=True,review=True,upstream='fixed original stage inputs')
def gpu(ex,cfg,progress):
 from frozen18 import predictor_init,replay
 index=checked(Path(os.environ['LAST'])/'checkpoint/fold0/panels.json',PANEL0_SHA)
 pred=predictor_init()
 old=replay(pred)
 assert old and all(i['identical_ids']and i['identical_dose']for i in old)
 strings=ex['smiles'].tolist();primary=pred._score(strings)
 pred.with_refinement(index,DATA/'development.npz',DATA/'measured.npy',rerank=True)
 secondary=pred._score(strings)
 progress('standalone primary and two-bank predictions')
 stage=OriginalCandidate(pred,**cfg);progress('registered references')
 result=stage.predict(strings,progress=progress)
 np.testing.assert_array_equal(result.packed,ex['packed'])
 np.testing.assert_array_equal(result.legacy,primary.ids);np.testing.assert_array_equal(result.review,secondary.ids)
 checks={}
 for name,index0 in [('single',np.array([0])),('reversed',np.arange(len(strings))[::-1])]:
  other=stage.predict([strings[j]for j in index0])
  for field in ('legacy','review','status','original_slots'):np.testing.assert_array_equal(getattr(result,field)[index0],getattr(other,field))
  for key,items in result.orders.items():np.testing.assert_array_equal(items[index0],other.orders[key])
  checks[name]=dict(rows=len(index0),all_ranks_identical=True,
      chemistry=float(np.max(abs(result.chemical_signal[index0]-other.chemical_signal))),
      spatial=float(np.max(abs(result.structural_signal[index0]-other.structural_signal))),
      positions=agreement(result.memory.ids[index0],other.memory.ids))
  progress('checked '+name)
 return result,dict(legacy=True,review=True,upstream='live molecule strings',legacy_tests=old,independence=checks,
    old_legacy=agreement(result.legacy,ex['legacy']),old_review=agreement(result.review,ex['review']),gpu_peak=torch.cuda.max_memory_allocated())
def run(live):
 assert ON_CX3
 started=time.time();torch.set_num_threads(THREADS)
 def step(label):log('candidate verification',label,round(time.time()-started,1))
 ex=fixture();cfg=arguments()
 output,validation=(gpu if live else cpu)(ex,cfg,step)
 review=compare(ex,output);step('archive verification')
 name='position_live'if live else'position_cpu'
 p=OUT/'spatial'/(name+'.npz')
 put(p,query=ex['rows'],status=output.status,chemical=output.chemical_signal,structural=output.structural_signal,
     candidates=output.memory.ids,source=output.memory.source,**output.orders)
 code=['position_live18','position_memory18','position_columns18','position_check18','position_assemble18','recognition_live18',
        'recognition_search18','recognition18','live18','live_inputs18','spatial_role18','rank_functions18','admit']
 done(name,[p],case=CASE,checks=validation,comparison=review,seconds=time.time()-started,
      spatial=cfg['spatial_digest'],memory=cfg['memory_digest'],source={v:sha(HERE/(v+'.py'))for v in code},
      notes='Selected changed and unchanged original benchmark development cases only. No measurements read for scored queries.')
 log('independent checks',review)
if __name__=='__main__':run('--live'in sys.argv)
