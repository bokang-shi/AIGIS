"""Reassemble pairwise calibration receipts and report co-activity changes."""
from set_results18 import *
import pair_data18 as pm
import pair_rank18 as pr
PAIR_ROOT=BASE/'remote/publication/pairmodel'
def checked(root,slot,m):
 path=root/f'slot{slot:02d}';z=path/'ready.json'
 note=sm.load(z);spec=note['spec'];cfg=spec['config']
 assert spec['manifest']==sm.CERT and spec['projection']==pm.PROJECTION
 assert sha(H/'pair_projection.json')==pm.PROJECTION
 assert spec['lgb']=='4.6.0'and spec['version']=='coactivity1'
 assert set(spec['scripts'])=={'pair_data18.py','pair_worker18.py','pair_rank18.py','set_data18.py','set_rank18.py'}
 assert all(sha(H/k)==h for k,h in spec['scripts'].items())
 assert 1<=slot<=24 and cfg['slot']==slot
 rep,v=divmod(slot-1,12);arm,fold=divmod(v,6)
 assert cfg['rep']==rep and cfg['fold']==fold and cfg['linked']==(arm==0)
 assert cfg['negative_rate']==pm.FREQ and cfg['seed']==41165+fold*743+rep*1787
 assert list(pr.POLICIES)==note['rules']
 assert (len(note['columns'])==135 if arm==0 else len(note['columns'])==77)
 assert tuple(u['name']for u in note['scores'])==(HELD if fold<5 else sm.TEST)
 heads=('reported','conditional','joint','supported','transfer')
 assert [x['head']for x in note['history']]==list(heads)
 train=[];test=[];checks=note['checks']
 for j,name in enumerate(HELD):
  p=sm.INPUT/(name+'.npz')
  assert sha(p)==m[name]['hash']
  x=load(p,'fold','component')
  a=x['fold']!=fold
  train.append(x['component'][a]);test.append(x['component'][~a])
  r=checks[j]
  assert r['name']==name and r['total']==int(a.sum())and r['veto']==int((~a).sum())
  assert r['measured_train_hash']==sm.stamp(np.flatnonzero(a).astype('i4'))
 assert not np.intersect1d(np.concatenate(train),np.concatenate(test)).size
 h=note['history']
 assert h[0]['samples']==h[2]['samples']==sum(z['sample']for z in checks)
 assert h[1]['samples']==h[3]['samples']==h[4]['samples']==h[0]['positive']==sum(z['both_measured']for z in checks)
 assert h[2]['positive']==h[1]['positive']==sum(z['both_active']for z in checks)
 method='paired' if arm==0 else 'unlinked'
 return path,note,dict(slot=slot,fold=fold,method=method,rep=rep,seed=cfg['seed'],job=note['job'],receipt=sha(z),
    samples=h[0]['samples'],measured=h[0]['positive'],positive=h[1]['positive'],fit=note['files']['joint.txt'],elapsed=note['elapsed'])

def scores_for(s,m,ids,b,run):
 path,note,info=run;name=s.name;fold=info['fold']
 p=path/(name+'.npz')
 assert sha(p)==note['files'][p.name]
 ix=np.flatnonzero(s.fold==fold)if name in HELD else np.arange(s.n)
 x=load(p)
 same=sm.same
 same(x['index'],ix);same(x['query_origin'],s.back[ix])
 assert str(x['axis_sha256'])==FULL and str(x['source_sha'])==s.source and str(x['input_sha'])==m[name]['hash']
 assert str(x['ids_sha'])==sm.stamp(ids[ix]) and str(x['breadth_sha'])==sm.stamp(b[ix])
 assert list(pr.POLICIES)==list(x['names'])
 top=x['top']
 row=next(r for r in note['scores']if r['name']==name)
 assert row['n']==len(ix) and row['index']==sm.stamp(x['index'])and row['top']==sm.stamp(top)
 assert top.shape==(len(pr.POLICIES),len(ix),10)and top.min()>=0 and top.max()<AXIS
 assert (np.diff(np.sort(top,axis=2),axis=2)>0).all()
 for k in range(0,len(ix),512):
  sl=slice(k,k+512)
  assert (top[:,sl,:,None]==ids[ix[sl]][None,:,None,:]).any(-1).all()
 mask=s.direct[b[ix]]
 for policy in ('preserve','chemistry'):
  v=top[pr.POLICIES.index(policy)]
  same(s.direct[v],mask)
  if policy=='preserve':same(v[mask],b[ix][mask])
 return ix,top

def reconstruct(s,m,ids,b,runs):
 seen=np.zeros(s.n,'i1');out=np.empty((len(pr.POLICIES),s.n,10),'i2')
 for run in runs:
  ix,top=scores_for(s,m,ids,b,run)
  seen[ix]+=1;out[:,ix]=top
 assert (seen==1).all()
 return out

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',type=Path,default=PAIR_ROOT)
 ap.add_argument('--slots',type=int,nargs='+')
 ap.add_argument('--full',action='store_true')
 opt=ap.parse_args()
 m=signature()
 slots=sorted(set(opt.slots or [i for i in range(1,25)if (opt.root/f'slot{i:02d}/ready.json').exists()]))
 if not slots:return stamp('No completed pair worker receipts')
 runs={k:checked(opt.root,k,m)for k in slots}
 available=[]
 for base in (1,7,13,19):
  group=tuple(range(base,base+6))
  if set(group)<=set(slots):
   for i,j in zip(group,range(base+6,base+12)):
    if base in (1,13)and j in slots:assert runs[i][1]['checks']==runs[j][1]['checks']
   available.append(group)
 assert not opt.full or len(available)*6==len(slots)
 rows=[]
 for name in NAMES:
  held=name in HELD
  active=[k for k in slots if held==(k%6>0)]
  if not active:continue
  s,ids,b=validated_roster(m,name)
  sub=subpanels(s,opt.full)
  if opt.full:
   rows.extend(metrics(s,'breadth',b,sub,'baseline'))
   for group in available:
    ix=group[:-1]if held else group[-1:]
    top=reconstruct(s,m,ids,b,[runs[k]for k in ix])
    meta=runs[ix[0]][2];tag=f"{meta['method']}_{meta['rep']+1}"
    local=[]
    for j,k in enumerate(pr.POLICIES):local.extend(metrics(s,k,top[j],sub,tag))
    for key in (PRIMARY(name),'dual_study'):
     if key not in sub:continue
     lead=max((v for v in local if v['scope']==key),key=lambda x:x['map_all'])
     stamp(name,tag,key,lead['policy'],round(lead['map_all'],6),lead['A10'],lead['W10'],lead['both_hits'])
    rows.extend(local)
  else:
   for key in active:
    ix,top=scores_for(s,m,ids,b,runs[key])
    keep=np.zeros(s.n,bool);keep[ix]=True
    candidate=top[pr.POLICIES.index('combined')]
    v=b.copy();v[ix]=candidate
    test={k:z&keep[s.q]for k,z in sub.items()if k in (PRIMARY(name),'dual_study')}
    for label,pred in [('breadth',b),('combined',v)]:
     for row in metrics(s,label,pred,test,'probe'):
      stamp(key,name,label,row['scope'],round(row['map_all'],6),row['both_hits'])
  del ids,b,s;gc.collect()
 if not opt.full:return
 DEST.mkdir(exist_ok=True,parents=True)
 key='pair'+'_'.join(f'{g[0]:02d}'for g in available)
 tsv(DEST/(key+'_runs.tsv'),[x[2]for x in runs.values()])
 tsv(DEST/(key+'_scores.tsv'),rows)
 logjson(DEST/(key+'_sources.json'),dict(code=sha(Path(__file__)),worker=sha(H/'pair_worker18.py'),shared=sha(H/'set_results18.py'),
     axis=FULL,projection=pm.PROJECTION,guard=GATE_SHA,slots=slots,
     scores=sha(DEST/(key+'_scores.tsv')),runs=sha(DEST/(key+'_runs.tsv'))))
if __name__=='__main__':main()

