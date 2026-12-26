"""Frozen late development predictions. No structural inputs for earlier cohorts."""
from rank_conflict_data18 import *
from pathlib import Path

ELIGIBLE=('offaxis','supported_late')
SP=BASE/'registry/geometry/contact23/verified'
PIN={'offaxis':'0e2487756fc649dbe5e57a4a12ba407d9e9dfc00a67195be00877ce672399506',
     'supported_late':'b40d96561af944e02ece588e0e23c5c1f8d10ecd8abef9bd4316774efed63f78'}
LENS={'offaxis':2951,'supported_late':45100}
PARTS=('site','max_site','blend','within_site','neutral','rand_null','null')
REFERENCES=('main_chemical','main_discovery','regional_discovery','main_confirmed','coverage_site')
STORE=DEST/'spatial'
def challenge(name,m,detail=False):
 if name not in ELIGIBLE:raise ValueError('Only the two approved late development rosters.')
 file=SP/f'scores/spatial_{name}.json';pin=sha(file)
 if pin!=PIN[name]:raise ValueError('Unverified structural release')
 receipt=sm.load(file)
 used={}
 def source(path):
  rel=path.relative_to(BASE).as_posix()
  key=rel if rel.startswith('registry/')else 'runtime/aigis/'+BASE.name+'/'+rel
  v={**receipt['sources'],**receipt['outputs']}[key]
  if path.stat().st_size!=v['size']or sha(path)!=v['sha256']:raise ValueError('Release mismatch '+key)
  used[rel]=v['sha256']
  return path
 approved=load(source(SP.parent/('application_'+name+'.npz')),'any_alias','panel_sha256','scaffold_alias')
 ix=np.flatnonzero(~approved['any_alias'])
 assert len(ix)==LENS[name]and str(approved['panel_sha256'])==sha(OUT/(name+'.npz'))
 assert sha(source(OUT/'publication_guard18.npz'))==GATE_SHA
 if name=='offaxis':
  source(OUT/'offaxis_identity.npz');source(OUT/'novelty18.npz')
 s,d,role=data(name,m)
 assert s.name==name
 sm.same(s.back,np.arange(len(approved['any_alias'])))
 assert s.direct.shape==(20429,) and s.direct.sum()==1593
 assert (s.direct[s.t]==(name==SUP)).all()
 inputs={k:(v if k=='known'else v[ix])for k,v in d.items()if k!='omit'}
 for relative in ('switch/{}.npz','staged/{}.npz','staged/{}_confidence.npz'):
  source(PUB/'results'/relative.format(name))
 # The only structural exposure flag is historical and fixed by the strict bank.
 # Map it onto the incoming twelve projected candidates, never onto query labels.
 qualified=load(source(SP/'qualification.npz'),'axis_sha256','admit','recipient')
 assert str(qualified['axis_sha256'])==FULL
 tagged=np.zeros(AXIS,bool)
 tagged[qualified['recipient'][qualified['admit'][0]]]=True
 assert tagged.sum()==1412
 historical=source(PUB/f'results/atlas/policy/{name}.npz')
 base=load(historical,'conservative','distinct','distinct_first','distinct_mid','distinct_mixed','distinct_relative','distinct_margin','query')
 assert str(base['query'])==str(approved['panel_sha256'])
 controls={k:base[k][ix]for k in ('distinct','conservative')}
 path=source(PUB/f'results/atlas/{name}/strict_corrected.npz')
 z=load(path,'values','unsupported','extra_values','omitted','nearest','query','registry')
 assert not z['omitted'][ix].any()and str(z['registry'])==FULL and str(z['query'])==str(approved['panel_sha256'])
 inputs.update(empirical=z['unsupported'][ix,:10],relative=base['distinct_relative'][ix].astype('f'),
    margin=base['distinct_margin'][ix].astype('f'),nearest=z['nearest'][ix].astype('f'),
    distinct_first=base['distinct_first'][ix],distinct_mid=base['distinct_mid'][ix],
    distinct_mixed=base['distinct_mixed'][ix])
 assert not s.direct[inputs['empirical']].any()
 def scored(path,*keys):
  r=load(source(path),'axis_sha256','panel_sha256','query_origin',*keys)
  assert str(r.pop('axis_sha256'))==FULL and str(r.pop('panel_sha256'))==str(approved['panel_sha256'])
  sm.same(r.pop('query_origin'),ix)
  return r
 spatial=SP/f'spatial/{name}_coverage.npz'
 rec=sm.load(source(spatial.with_suffix('.json')))
 assert rec['sha']==sha(spatial)
 keys=[key+end for key in PARTS for end in ('','_all','_confidence')]
 for k,x in scored(spatial,*keys).items():
  if k in PARTS:assert not s.direct[x].any()
  inputs[k]=x[:,:12]
 path=SP/f'latent/combo_-1_{name}.npz'
 card=path.with_suffix('.json')
 combo={'offaxis':'34cfdd91710042ccf30bc8ca44ea4d7e1da97721d7659784c2b4a02a7a827877',
      'supported_late':'5149b666f6c07ed0fd67518c39d18abbcd265161c29862d2a56bfae53349baae'}
 if sha(card)!=combo[name]:raise ValueError('Projection trust')
 meta=sm.load(card)
 assert meta['panel']==name and meta['fold']==-1 and meta['n']==len(ix)
 assert meta['script']==sha(H.parent/'registry/geometry/contact23/coincidence.py')
 assert sha(path)==meta['digest']
 extra=load(path,'query_origin','axis_sha256','panel_sha256','fold','cover_standard','cover_standard_off','cover_standard_leaders')
 assert str(extra.pop('axis_sha256'))==FULL and str(extra.pop('panel_sha256'))==str(approved['panel_sha256'])
 assert int(extra.pop('fold'))==-1 and not s.direct[extra['cover_standard_off']].any()
 sm.same(extra.pop('query_origin'),ix)
 inputs.update(extra)
 inputs['tagged']=tagged
 assert tagged[inputs['empirical']].all()
 for f in (card,path):used[f.relative_to(BASE).as_posix()]=sha(f)
 controls.update(scored(SP/f'scores/spatial_{name}.npz',*REFERENCES))
 controls.update(chemical_combined=inputs['combined'],breadth=inputs['base'],rank_priority=inputs['p'])
 sm.same(controls['coverage_site'],inputs['site_all'][:,:10])
 expected=pd.read_table(source(SP/f'scores/spatial_{name}_scores.tsv'))
 keep=~approved['any_alias'][s.q]
 scopes={'identity':keep&s.scopes[PRIMARY(name)]}
 if name=='offaxis':
  scopes['hard']=keep&exposures.chronology(s)['absent_and_novel']
 scopes['unseen_scaffold']=scopes['identity']&~approved['scaffold_alias'][s.q]
 for tag,mask in scopes.items():
  assert mask.any()and not np.any(mask&~keep)
  v=expected[(expected.scope==tag)&(expected.method=='breadth')].iloc[0]
  assert count(mask&(s.y==1))==v.active and count(mask&(s.y==0))==v.weak
  assert len(np.unique(s.q[mask&(s.y==1)]))==v.queries
 proof=dict(scope=name,manifest=pin,role=role,paths=used,mask=sm.stamp(ix.astype('i4')),
   gate=GATE_SHA,axis=FULL,dates=[2024,2025],eligible=len(ix),rejected=len(s.back)-len(ix))
 return s,ix,inputs,controls,scopes,proof,expected

def full(s,ix,v):
 a=np.broadcast_to(np.arange(10,dtype='i4'),(s.n,10)).copy()
 a[ix]=v[:,:10]
 return a

def checks():
 m=signature()
 for name in ELIGIBLE:
  s,ix,x,controls,scopes,proof,ref=challenge(name,m)
  for method,pred in controls.items():
   r=sc._pair_rank(full(s,ix,pred),s.q,s.t)
   for key,mask in scopes.items():
    if method=='rank_priority':continue
    v=ref[(ref.scope==key)&(ref.method==method)].iloc[0]
    z=sc._query_metrics(s.n,s.q[mask],s.y[mask],r[mask])
    assert abs(z['map10_all'][z['active']>0].mean()-v.map10)<1.e-7
    assert count(mask&(r>0)&(s.y==1))==v.active10 and count(mask&(r>0)&(s.y==0))==v.weak10
  stamp(name,len(ix),len(controls),proof['rejected'])
if __name__=='__main__':checks()
