"""Adapt a Phase XVII receiver to complete competition over reviewed humans.
Keeps allocation and within-stratum scores separate. No unobserved score is a negative.
"""
from pred18 import *
import argparse
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'registry'))
from receiver18 import Receiver,projection
receiver_dir=A/'full/phase17/deploy' if LOCAL else I/'receiver'
def raw_queries(p):
 if 'packed'in p:
  name=p['name'];f=I/'evaluation'/(name+'_features.npz');x=read(f,'molecule','panel_sha256')
  assert str(x['panel_sha256'])==sha(I/'evaluation'/(name+'.npz'))
  return x['molecule']
 bank=np.load(D/'molecule.npy',mmap_mode='r')
 return bank[p['ix']]
def get_receiver(name,dev='cuda'):
 return Receiver(receiver_dir/(name+'.npz'),D/'molecule.npy',device=dev)
def support_counts(name):
 data=read(receiver_dir/(name+'.npz'),'lig','target','label','donors')
 d=axis()['legacy_to_row'][data['donors']]
 t=d[data['target']]
 def counts(y):
  ok=(data['label']==y)&(t>=0)
  keys=np.unique(data['lig'][ok].astype('i8')*len(axis()['acc'])+t[ok])
  return np.bincount(keys%len(axis()['acc']),minlength=len(axis()['acc'])).astype('i4')
 return np.column_stack([counts(1),counts(0)])
@torch.inference_mode()
def rebalance(template,within,parts):
 # Rank every member inside each training-defined evidence class, using that
 # class's ordered template scores. No quota depends on hidden outcome labels.
 out=torch.empty_like(template)
 for idx in parts[1]:
  col=template.index_select(1,idx).sort(dim=1,descending=True,stable=True).values
  order=within.index_select(1,idx).argsort(dim=1,descending=True,stable=True)
  out.scatter_(1,idx[order],col)
 return out
@torch.inference_mode()
def channels(model,raw):
 codes,near,votes,knn=model.prepare(raw)
 e=model.evidence(codes,near,votes)
 e['assigned']=rebalance(e['template'],e['within'],model.parts)
 e['standard']=(e['field']-model.shift)/model.scale
 return e,knn
def unit(x,cap=10.):
 h=x.float()
 return ((h-h.mean(1,keepdim=True))/h.std(1,keepdim=True).clamp_min(.0001)).clamp(-cap,cap)
def delta(x):
 # Relative to the ten-slot admission margin. Scale by the 1st to 80th span
 # so different, non-probabilistic component logits have finite leverage.
 v=x.topk(80,dim=1).values
 return ((x-v[:,9:10])/(v[:,:1]-v[:,-1:]).clamp_min(.002)).clip(-2.,2.)
def compact_scores(model,e):
 a=e['assigned'];w=e['within']
 return dict(receiver=a,local=e['local'],field=e['standard'],transport=e['transported'],within=w,prior=e['prior'])
def check_permitted(p,model,fit):
 assert np.array_equal(model.acc,axis()['acc'])
 obs=read(receiver_dir/(fit+'.npz'),'lig','target','donors','label')
 donor=obs['donors'][obs['target']]
 i=model.library[obs['lig']]
 s=read(B/'study.npz','t','i','y','doc')
 def key(t,i,y):return (i.astype('i8')*2637+t)*2+y
 if p['name'] in ('prot0','family1'):
  assert fit==p['name']
  _,b=split(fit);base=b['tr']
  assert not np.isin(i,p['ix']).any()
 else:
  v=read(I/'evaluation'/(p['name']+'.npz'),'train17','omit_doc17')
  base=np.flatnonzero(v['train17'])
  assert not np.isin(s['doc'][base],v['omit_doc17']).any()
 assert not np.intersect1d(axis()['legacy_seq_group'][donor],axis()['seq_group'][p['hold']]).size
 actual=key(donor,i,obs['label']);allowed=key(s['t'][base],s['i'][base],s['y'][base])
 assert np.isin(actual,allowed).all()
 strict=key(s['t'][p['tr']],s['i'][p['tr']],s['y'][p['tr']])
 return dict(source_family=fit,trained_on=len(actual),permitted=len(allowed),equivalent_row_keys=bool(np.array_equal(np.sort(actual),np.sort(strict))),historical_legacy_extra=int((axis()['legacy_to_row'][donor]<0).sum()),bank_sha=model.fingerprint)
def run_receiver(name,fit,batch=64,pilot=False):
 p=panel(name);model=get_receiver(fit);check=check_permitted(p,model,fit);stamp(name,check)
 raw=raw_queries(p)
 folder=R/'auxiliary'/'receiver'/name
 header='r_'+fit
 nm=header+'_'+name
 if not pilot and (J/(nm+'.json')).is_file():
  record=verified(nm);assert record['model']==check;stamp('previously verified',nm);return
 sources={};agreement=lo=0
 prof=[];t0=time.time()
 for start in range(0,len(raw),batch):
  slab=raw[start:start+batch];e,_=channels(model,slab);g=compact_scores(model,e)
  old=model.ranked(e,10)[0];now=g['receiver'].topk(10,dim=1).indices
  agreement+=int((old==now).sum());lo+=old.numel()
  if not start:
   stamp('allocation parity',agreement,lo)
   assert agreement>=lo*.99
   if pilot:
    probe=model.predict(slab[:1],k=10)
    stamp('batch-one',int((probe['top'][0]==now[0].cpu().numpy()).sum()));return
  for k,y in g.items():
   if k not in sources:sources[k]=Collector(p,header+'_'+k,160 if k=='receiver'else 100)
   sources[k].add(start,y)
  if start%4096==0:stamp(start,'elapsed',round(time.time()-t0))
  del g,e
 tab=[];paths=[]
 for k,x in sources.items():
  path,m=x.finish(folder,training_equivalent=check['equivalent_row_keys'],bank_sha=model.fingerprint)
  tab.append(m);paths.append(path)
 f=F/'receiver'/(nm+'.tsv');table(f,tab);paths.append(f)
 done(nm,paths,**summary(p),model=check,parity=agreement,slots=lo)
if __name__=='__main__':
 opt=argparse.ArgumentParser();opt.add_argument('--batch',type=int,default=64);opt.add_argument('--pilot',action='store_true')
 opt.add_argument('--fit');opt.add_argument('--panels')
 args=opt.parse_args()
 torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 names=args.panels.split(',')if args.panels else [('prot0',),('family1',)][SLOT-1]
 for name in names:run_receiver(name,args.fit or name,args.batch,args.pilot)
