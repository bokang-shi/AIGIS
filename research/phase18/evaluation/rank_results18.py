"""Verify 48-slot LambdaRank teacher deliveries and score complete v2 ensembles."""
from set_results18 import *
import rank_data18 as rm
import rank_rule18 as rr
RANK_ROOT=BASE/'remote/publication/rankteacher'
METHODS=('linked','omitted','balanced')

def checked(root,slot,m):
 path=root/f'slot{slot:02d}'
 card=path/'ready.json';note=sm.load(card);spec=note['spec'];cfg=spec['config']
 assert cfg==rm.configuration(slot)
 typ=METHODS[cfg['arm']];fold=cfg['fold']
 assert spec['lgb']=='4.6.0'and spec['manifest']==sm.CERT and spec['projection']==rm.PROJECTION
 assert set(spec['scripts'])=={'rank_worker18.py','rank_rule18.py','rank_data18.py','pair_data18.py','set_data18.py','set_mix18.py'}
 assert all(sha(H/k)==v for k,v in spec['scripts'].items())
 assert tuple(note['rules'])==rr.POLICIES
 assert tuple(v['name']for v in note['scores'])==(HELD if fold<5 else sm.TEST)
 h=note['history']
 assert [k['name']for k in h]==['reported','sign','retrieval','rank','within']
 assert [k['rounds']for k in h]==[166,140,166,140,140]
 assert len(note['columns'])==(132 if cfg['linked']else 104)
 assert set(v.split('_',2)[0]for v in note['columns'])=={'x'}
 samples=0;positive=0;measured=0;groups=0;choices=0;side=0
 train=[];test=[]
 for name,z in zip(HELD,note['checks']):
  p=sm.INPUT/(name+'.npz');x=load(p,'fold','component');assert sha(p)==m[name]['hash']
  tr=x['fold']!=fold
  assert z['name']==name and z['total']==int(tr.sum())and z['veto']==int((~tr).sum())
  assert z['hash']==sm.stamp(np.flatnonzero(tr).astype('i4'))
  train.append(x['component'][tr]);test.append(x['component'][~tr])
  samples+=z['sample_size'];positive+=z['active'];measured+=z['measured'];groups+=z['queries']
  choices+=z['choices'];side+=z['by_role']
 assert not np.intersect1d(np.concatenate(train),np.concatenate(test)).size
 assert [v['samples']for v in h]==[samples,measured,samples,choices,side]
 assert [v['positive']for v in h]==[measured,positive,positive,positive,positive]
 assert h[3]['groups']==groups and h[4]['groups']>=groups
 return path,note,dict(slot=slot,method=typ,fold=fold,seed=cfg['seed'],job=note['job'],receipt=sha(card),
   samples=samples,measured=measured,positive=positive,queries=groups,rank_items=choices,roles=side,
   fit=note['files']['rank.txt'],elapsed=note['elapsed'])

def scores_for(s,m,ids,b,run):
 path,note,info=run;name=s.name;fold=info['fold']
 p=path/(name+'.npz');assert sha(p)==note['files'][p.name]
 ix=np.flatnonzero(s.fold==fold)if name in HELD else np.arange(s.n)
 x=load(p)
 sm.same(x['index'],ix);sm.same(x['query_origin'],s.back[ix])
 assert str(x['axis_sha256'])==FULL and str(x['source_sha'])==s.source and str(x['input_sha'])==m[name]['hash']
 assert str(x['ids_sha'])==sm.stamp(ids[ix]) and str(x['breadth_sha'])==sm.stamp(b[ix])
 assert tuple(x['names'])==rr.POLICIES
 top=x['top']
 row=next(r for r in note['scores']if r['name']==name)
 assert row['n']==len(ix)and row['index']==sm.stamp(x['index'])and row['top']==sm.stamp(top)
 assert top.shape==(len(rr.POLICIES),len(ix),10)and top.min()>=0 and top.max()<AXIS
 assert (np.diff(np.sort(top,axis=2),axis=2)>0).all()
 for k in range(0,len(ix),512):
  sl=slice(k,k+512)
  assert (top[:,sl,:,None]==ids[ix[sl]][None,:,None,:]).any(-1).all()
 mask=s.direct[b[ix]]
 for policy in ('transfer','response','sharp','chemistry'):
  v=top[rr.POLICIES.index(policy)]
  sm.same(s.direct[v],mask)
  if policy=='transfer':sm.same(v[mask],b[ix][mask])
 return ix,top

def reconstruct(s,m,ids,b,runs):
 seen=np.zeros(s.n,'i1');out=np.empty((len(rr.POLICIES),s.n,10),'i2')
 for run in runs:
  ix,top=scores_for(s,m,ids,b,run)
  seen[ix]+=1;out[:,ix]=top
 assert (seen==1).all()
 return out

def matching(runs):
 for k in range(1,7):
  if k not in runs:continue
  first=runs[k][1]['checks']
  if k+6 in runs:assert first==runs[k+6][1]['checks']
  if k+12 in runs:
   for v,w in zip(first,runs[k+12][1]['checks']):
    assert all(v[u]==w[u]for u in v if u!='balance_hash')
    assert v['balance_hash']!=w['balance_hash']

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',type=Path,default=RANK_ROOT)
 ap.add_argument('--slots',type=int,nargs='+')
 ap.add_argument('--full',action='store_true')
 opt=ap.parse_args();m=signature()
 slots=sorted(set(opt.slots or [i for i in range(1,19)if (opt.root/f'slot{i:02d}/ready.json').exists()]))
 if not slots:return stamp('No complete rank teacher receipts')
 runs={slot:checked(opt.root,slot,m)for slot in slots};matching(runs)
 groups=[]
 for i in (1,7,13):
  g=tuple(range(i,i+6))
  if set(g)<=set(slots):groups.append(g)
 if opt.full:assert len(groups)*6==len(slots)
 result=[]
 for name in NAMES:
  held=name in HELD
  eligible=[j for j in slots if (j%6>0)==held]
  if not eligible:continue
  s,ids,base=validated_roster(m,name)
  sub=subpanels(s,opt.full)
  if opt.full:
   result+=metrics(s,'breadth',base,sub,'baseline')
   for group in groups:
    chosen=group[:-1]if held else group[-1:]
    items=[runs[j]for j in chosen]
    top=reconstruct(s,m,ids,base,items)
    method=items[0][2]['method'];rows=[]
    for k,x in zip(rr.POLICIES,top):rows+=metrics(s,k,x,sub,method)
    for key in (PRIMARY(name),'dual_study'):
     if key in sub:
      leaders=sorted([r for r in rows if r['scope']==key],key=lambda r:r['map_all'],reverse=True)[:2]
      stamp(s.name,method,key,[(r['policy'],round(r['map_all'],6),r['A10'],r['W10'],r['both_hits'])for r in leaders])
    result+=rows
    del top
  else:
   for j in eligible:
    ix,top=scores_for(s,m,ids,base,runs[j])
    loc=np.full(s.n,-1,'i4');loc[ix]=np.arange(len(ix))
    for key in (PRIMARY(name),'dual_study'):
     if key not in sub:continue
     pick=sub[key]&(loc[s.q]>=0)
     q,t,y=s.q[pick],s.t[pick],s.y[pick]
     if not len(q):continue
     values={}
     for k,v in [('breadth',base[ix]),*zip(rr.POLICIES,top)]:
      r=sc._pair_rank(v,loc[q],t)
      w=sc._query_metrics(s.n,q,y,r)
      values[k]=(round(sc._avg(w['map10_all'][w['active']>0]),6),int(((r>0)&(y==1)).sum()),int(((r>0)&(y==0)).sum()))
     lead=max(rr.POLICIES,key=lambda k:values[k][0])
     stamp('probe',j,s.name,key,values['breadth'],lead,values[lead])
  del s,ids,base;gc.collect()
 if opt.full:
  DEST.mkdir(exist_ok=True,parents=True)
  key='teacher'+'_'.join(f'{g[0]:02d}'for g in groups)
  tsv(DEST/(key+'_runs.tsv'),[v[2]for v in runs.values()])
  tsv(DEST/(key+'_scores.tsv'),result)
  logjson(DEST/(key+'_sources.json'),dict(code=sha(Path(__file__)),worker=sha(H/'rank_worker18.py'),shared=sha(H/'set_results18.py'),
     axis=FULL,projection=rm.PROJECTION,guard=GATE_SHA,slots=slots,
     scores=sha(DEST/(key+'_scores.tsv')),runs=sha(DEST/(key+'_runs.tsv'))))
if __name__=='__main__':main()

