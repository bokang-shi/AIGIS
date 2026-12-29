"""Independent historical partner predictions among domain-disjoint candidates.

Only the unlinked role is rerouted. No assessed molecule, label, study or target
identity is used by the fit, expert selection, alignment or scoring. Domain
membership is computed relative to the whole donor bank.
"""
from partner_export18 import *
from partner_freeze18 import audit
BASE_KEYS=('disjoint','report','pooled','similarity','sequence','prior','direct','balanced','specific','affinity','dated','matched','strong')
def domain(s,src,out):
 old=sm.load(src/'ready.json')
 assert old['version']==lgb.__version__
 for k,h in old['files'].items():assert sm.sha(src/k)==h
 assert old['fit_code']==sm.sha(H/'partner_fit18.py') and old['input_code']==sm.sha(H/'partner_input18.py')
 pooled={k:lgb.Booster(model_file=str(src/(k+'.txt')))for k in TASKS}
 raw=relations(s);p=peak(s,raw)
 exposure,freq=historical_prior(s)
 assert old['proof']==s.proof
 v=sm.read(DATE/f'presence/{s.name}.npz','full','annotations','network','coverage','early','intrinsic')
 c=sm.read(DATE/f'reference/{s.name}.npz','template_mean','template_sd','within_q99','within_mean','within_sd')
 feat=encoding(s,raw,p,slice(None),s.d)
 seq=s.sequence[s.d]
 eligible=(feat[:,:,DIMS.index('pfam')]==0)&(seq[:,None]!=seq[None,:])
 evidence=(s.group==0)
 assert np.array_equal((s.group==1),((raw[DIMS.index('pfam')].max(0)>0)&(s.group!=2)))
 assert not raw[DIMS.index('pfam')][:,evidence].any()
 matrix=np.flatnonzero(evidence)
 # Separate measure of retrieval in an intentionally small conditional domain,
 # with no known sequence identity and no shared Pfam for each edge.
 rows,ledger=cv(s,feat,eligible,True)
 out.mkdir(parents=True,exist_ok=True)
 report(out/'historical.tsv',rows)
 scores0,detail=train(s,feat,eligible)
 artifact=['historical.tsv']
 heads={}
 for k,v0 in scores0.items():
  f=out/(k+'.txt')
  f.write_text(v0.model_to_string(),encoding='utf8',newline='\n');artifact.append(f.name)
  heads[k]=lgb.Booster(model_file=str(f))
 for k,z in scores(scores0,feat[:8]).items():sm.same(scores(heads,feat[:8])[k],z)
 del feat,scores0;gc.collect()
 marker('fitted',s.name,'historical disjoint',detail['recovery']['positive'])
 size=48
 ids={k:np.empty((s.k,size),'i2')for k in BASE_KEYS}
 # Training-reference intensity and annotation estimates have no measured
 # supervision from an unlinked recipient. They need explicit prior controls.
 prop=1.3*exposure+.5*freq+.48*v['intrinsic']+.17*v['network']
 steep=2.1*exposure+.40*freq+2.5*(.62*freq+.85*v['full']-.65*v['coverage'])
 gap=c['within_q99']-c['within_mean']
 affinity=np.log1p(gap.clip(0))+np.log1p(c['template_sd'])
 affinity=(affinity-np.median(affinity[evidence]))/(np.std(affinity[evidence])+.02)
 for a in range(0,s.k,24):
  sl=slice(a,a+24)
  x=encoding(s,raw,p,sl,matrix)
  l=combine(scores(heads,x),x)
  o=combine(scores(pooled,x),x)
  direct=l['positive']
  t=np.sort(direct,axis=1)
  j=prop[matrix]
  other=6.*l['similarity']+2.7*l['reciprocal']
  consensus=.56*direct+.28*o['positive']+.16*same_scale(other,t)
  vals=dict(
     disjoint=direct+j,
     report=same_scale(l['study'],t)+j,
     pooled=same_scale(o['positive'],t)+j,
     similarity=same_scale(other,t)+j,
     sequence=same_scale(l['sequence'],t)+j,
     prior=np.broadcast_to(j,direct.shape),
     direct=direct,
     balanced=consensus+.75*j,
     specific=consensus+.35*j-.55*freq[matrix],
     affinity=consensus+1.25*j+.89*affinity[matrix],
     dated=consensus+1.9*v['early'][matrix],
     strong=o['positive']+steep[matrix])
  for k,x0 in vals.items():
   order=np.argsort(-x0,axis=1,kind='stable')[:,:size]
   ids[k][sl]=matrix[order]
  if a%168==0:marker('unlinked',s.name,a+len(x))
 permutation=relabel(s)
 ids['matched']=ids['disjoint'][permutation]
 for k,v0 in ids.items():
  assert np.all(s.group[v0]==0) and np.all(np.diff(np.sort(v0,axis=1),axis=1)>0)
  assert v0.min()>=0 and v0.max()<N
 sm.save(out/'domain.npz',**ids,donors=s.d,group=s.group,axis_sha256=sm.AXIS,fit_sha256=SOURCES[s.name])
 artifact+=['domain.npz']
 proof=dict(axis=sm.AXIS,guard=sm.GATE,arm=s.name,source=sm.sha(src/'ready.json'),lock=audit(),models=detail,folds=ledger,
   files={k:sm.sha(out/k)for k in artifact},ids={k:sm.stamp(z)for k,z in ids.items()},permutation=sm.stamp(permutation),
   recipient_count=len(matrix),pool=sm.stamp(matrix),training=sm.stamp(eligible),proof=s.proof,
   code=sm.sha(H/'partner_domain18.py'),version=lgb.__version__)
 sm.dump(out/'ready.json',proof);marker('committed',s.name,sm.sha(out/'ready.json'))
def main(name):
 src=OUT/name
 location=src/'domain'
 if (location/'ready.json').is_file():
  d=sm.load(location/'ready.json')
  assert d['code']==sm.sha(H/'partner_domain18.py') and d['source']==sm.sha(src/'ready.json')
  assert d['lock']==audit() and all(sm.sha(location/k)==v for k,v in d['files'].items())
  print('verified',name,sm.sha(location/'ready.json'));return
 domain(training(name),src,location)
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('names',nargs='+',choices=tuple(SOURCES))
 for name in q.parse_args().names:main(name);gc.collect()
