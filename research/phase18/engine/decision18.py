"""End-to-end full-axis reruns of admission decisions, with no candidate truncation.

All joint comparisons are on aligned measurements from a single challenge.
Scores are ordering criteria, not binding probabilities.
"""
from allocation18 import *
from prior18 import Exposure
from protected18 import adjust,protected
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation'))
import supported18

def get_panel(name):
 return supported18.panel(I,B,A/'full')if name=='supported_late'else panel(name)
def learned(selector,fit):
 if not selector:return {}
 if fit=='bdb':raise ValueError('The BDB filter excludes episodes used in model selection')
 spec=load(M/'allocation/chosen.json')
 assert spec['axis']==str(axis()['axis_sha256'])and list(PARAMS)==spec['dimensions']
 assert spec['population']==['prot0','family1']
 for k,h in spec['sources'].items(): assert groupcheck(panel(k))==h
 return {k:anchor(**v['weights'])for k,v in spec['weights'].items()}
def presence(model,fit):
 path=A/'full/phase17/presence'/(fit+'.npz')if LOCAL else I/'receiver'/('presence_'+fit+'.npz')
 return Exposure(model,path)
def reference_scores(model,e,exposure,k=160):
 template=e['template'];within=e['within']
 z={}
 base=model.ranked(e,k)[0];supported=model.g[base]==2
 z['receiver']=base
 z['direct_only']=within.masked_fill(model.g[None,:]!=2,-torch.inf).topk(k,dim=1).indices
 z['mapped_only']=e['assigned'].masked_fill(model.tensor((model.legacy<0)[None,:],torch.bool),-torch.inf).topk(k,dim=1).indices
 z['stable']=e['assigned'].topk(k,dim=1).indices
 for key in ('full_high','full_linked'):
  v=exposure.apply(e,key)
  z[key]=rebalance(v['template'],v['within'],model.parts).topk(k,dim=1).indices
 for key in ('full_high_both','linked','full_high_linked','network_both','shuffled_both','dated_both'):
  v=adjust(model,exposure,e,key)
  z['preserve_'+key]=new=protected(model,v,k)[0]
  if not(torch.equal(model.g[new]==2,supported)and torch.equal(base[supported],new[supported])):
   raise ValueError('Protected slot mismatch')
 return z
def adaptive_scores(model,e,exposure,knn,weights,ref,k=160):
 z={'receiver':model.ranked(e,k)[0]}
 src=allocation_input(model,ref,e,knn)
 bias=adjust(model,exposure,e,'full_high_both')
 done={}
 for key,w in weights.items():
  if w.tobytes()in done:
   which=done[w.tobytes()]
   for sub in ('adaptive_','guard_','prior_guard_'):z[sub+key]=z[sub+which]
   continue
  template,within=adjusted(model,e,src,w);v=dict(e,template=template,within=within,original_template=e['template'])
  z['adaptive_'+key]=rebalance(template,within,model.parts).topk(k,dim=1).indices
  z['guard_'+key]=protected(model,v,k)[0]
  combined=dict(v,template=template+(bias['template']-e['template']),within=within+(bias['within']-e['within']))
  z['prior_guard_'+key]=protected(model,combined,k)[0]
  done[w.tobytes()]=key
 return z
def stats(p,model,ix):
 n10=ix[:,:10]
 direct=model.group[n10]==2;new=model.legacy[n10]<0
 return dict(**metrics(p,ix),direct=int(direct.sum()),direct_fraction=float(direct.mean()),offaxis=int(new.sum()),offaxis_fraction=float(new.mean()),
   direct_first=int(direct[:,0].sum()),offaxis_first=int(new[:,0].sum()),total_proteins=int(np.unique(n10).size))
def rerun(name,selector=False,batch=48,pilot=False,device='cuda'):
 p=get_panel(name);fit=receiver_name(name);model=get_receiver(fit,device)
 check=check_permitted(p,model,fit)
 if name=='supported_late':
  assert fit=='common' and np.all(model.group[p['t']]==2)
  p=supported18.prediction_view(p)
 stamp('approved',name,groupcheck(p),check)
 raw=raw_queries(p)
 ext=presence(model,fit);ref=reference(model,fit)if selector else None;weights=learned(selector,fit)
 label='adaptive'if selector else 'anchors'
 ident=dict(name=name,source=groupcheck(p),model=model.fingerprint,exposure=ext.sha,reference=(ref.sha if ref else None),
             allocations={k:v.tolist()for k,v in weights.items()},code=sha(Path(__file__)),batch=batch,k=160)
 task=label+'_'+name
 if not pilot and (J/(task+'.json')).is_file():
  assert verified(task)['spec']==ident
  stamp('already committed',task);return
 folder=O/'decisions'/name
 work=SCR/'decisions'/label/name
 t0=time.time();blocks=[]
 for row in range(0,len(raw),batch*36):
  part=work/f'b{row:06d}.npz';refpart=part.with_suffix('.json');blocks.append(part)
  if not pilot and part.exists() and refpart.exists():
   h=load(refpart)
   if h['spec']==ident and sha(part)==h['sha']:continue
  out={}
  for lo in range(row,min(len(raw),row+batch*36),batch):
   v=raw[lo:lo+batch];e,knn=channels(model,v)
   rank=adaptive_scores(model,e,ext,knn,weights,ref)if selector else reference_scores(model,e,ext)
   for k,g in rank.items():
    out.setdefault(k,[]).append(g.cpu().numpy().astype('i2'))
   if pilot:
    stamp('pilot',list(out),'shape',rank['receiver'].shape,round(time.time()-t0,2))
    assert torch.equal(rank['receiver'],model.ranked(e,160)[0])
    return
   del e,rank,knn
  save(part,**{k:np.concatenate(v)for k,v in out.items()});write(refpart,dict(sha=sha(part),spec=ident))
  stamp(task,row,round(time.time()-t0,2))
 rows=[];outputs=[]
 with np.load(blocks[0],allow_pickle=False)as v:names=v.files
 direct=None
 for k in names:
  ix=np.concatenate([read(f,k)[k]for f in blocks])
  assert ix.shape==(len(p['ix']),160)and ix.min()>=0 and ix.max()<20429
  assert (np.diff(np.sort(ix,axis=1),axis=1)>0).all()
  if k=='receiver':direct=np.where(model.group[ix]==2,ix,-1)
  if k.startswith(('preserve_','guard_','prior_guard_')):assert np.array_equal(np.where(model.group[ix]==2,ix,-1),direct)
  state=stats(p,model,ix)
  rows.append(dict(panel=name,method=k,**state))
  if name=='supported_late' and k.startswith(('preserve_','guard_','prior_guard_')):
   for field in ('map10','hits10','weak10','hit1','recall10'):assert state[field]==rows[0][field]
  f=folder/(label+'_'+k+'.npz')
  save(f,axis_sha256=axis()['axis_sha256'],source_sha=groupcheck(p),bank_sha=model.fingerprint,top=ix,order=ix[:,:10],method=k)
  outputs.append(f)
  stamp(k,round(state['map10'],6),state['hits10'],state['weak10'])
 f=F/'decisions'/(task+'.tsv');table(f,rows);outputs.append(f)
 done(task,outputs,spec=ident,eligibility=check,elapsed=time.time()-t0,**summary(p))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--panels');ap.add_argument('--adaptive',action='store_true')
 ap.add_argument('--pilot',action='store_true');ap.add_argument('--batch',type=int,default=48)
 args=ap.parse_args();torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 names=args.panels.split(',')if args.panels else [('prot0',),('family1',),('offaxis','offaxis_c34_clean','offaxis_natural'),('supported_late',),('offaxis_bdb',)][SLOT-1]
 for name in names:rerun(name,args.adaptive,args.batch,args.pilot)
