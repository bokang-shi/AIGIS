"""Read-only audit of chemistry-crossed target- and domain-block calibration.

This file neither fits estimators nor imports any campaign estimator. The
two admitted historical development splits and dated mask are mandatory.
"""
from policy_audit18 import *
from scipy.sparse import load_npz
import gc

PACK=OUT/'colder'
CROSS=OUT/'crossed_audit'
SCENARIOS=('chemistry','sequence','family','family_dynamic','family_balanced')
RULES=('joint_evidence','transfer_selective','protect_unknown')
EXCLUDED={'domain','observations','prior_coverage','exposure','early_exposure','molecular_function','prior','prior_slot','prior_rank'}
FROZEN='b55b30c214ead3bc0b6d9e7604a47760f780aa4e32d19677ea365cd2f9dfd79e'
def jsonread(p):return json.loads(p.read_text('utf8'))
def sha_array(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def same(a,b):np.testing.assert_array_equal(a,b)
def panel(name,compare_features=True):
 if name not in HELD:raise ValueError('development only')
 s=build(name)
 info=jsonread(PACK/(name+'.json'))
 assert info['name']==name and info['code']==FROZEN
 assert info['sha256']==sha(PACK/(name+'.npz'))
 assert info['axis']==sha(REG/'full/axis.npz') and info['pfam']==sha(REG/'full/pfam.npz')
 record=PUB/f'journal/seats_{name}.json'
 assert info['input']==sha(record) and info['query_fold']==s.details['fold_sha']
 origin=dict(panel=name,bank=s.details['fit'],fit=s.details['fit_sha'],source=s.source,axis=FULL)
 archive=jsonread(record)
 assert info['source']==origin=={k:archive['spec'][k]for k in origin}
 fields=['query_origin','ids','q','t','y','train_label','fold','original','sequence','family','supported','axis_sha256','columns']
 z=load(PACK/(name+'.npz'),*fields,*(['x']if compare_features else []))
 assert str(z['axis_sha256'])==FULL
 same(z['query_origin'],s.back);same(z['fold'],s.fold);same(z['supported'],s.direct)
 same(z['original'],original(s)[0][PRE])
 for key in 'qty':same(z[key],getattr(s,key)[s.scopes['held_only']])
 assert len(z['q'])==info['events'] and int(z['y'].sum())==info['positive']
 # Reconstruct the sparse ternary lookup independently from the approved rows.
 ids=sc._top(z['ids'],s.n,AXIS)
 assert ids.shape==(s.n,12) and not s.direct[ids].any()
 x=z['q'].astype('i8')*AXIS+z['t'];assert np.all(np.diff(x)>0)
 slots=np.arange(s.n)[:,None]*AXIS+ids
 pos=np.searchsorted(x,slots).clip(max=len(x)-1)
 truth=np.where(x[pos]==slots,z['y'][pos],-1).astype('i1')
 same(z['train_label'],truth)
 assert count(truth>=0)==info['measured_in_prefix'] and count(truth==1)==info['active_in_prefix']
 # Compare streamed source batches, including the feature bytes if requested.
 start=0;seen={}
 for rel,h in sorted(archive['files'].items()):
  key=Path(rel.replace('\\','/'))
  if key.suffix!='.npz':continue
  assert key.parent==Path('publication/results/seats')/name
  chunk=BASE/key
  assert key.stem==f'p{start:06d}' and sha(chunk)==h
  d=load(chunk,'ids','columns',PRE,*(['x']if compare_features else []))
  end=start+len(d['ids'])
  same(d['columns'],z['columns']);same(d['ids'][:,12:],ids[start:end]);same(d[PRE],z['original'][start:end])
  if compare_features:
   cut=z['x'][start:end];assert cut.shape==(end-start,12,len(z['columns'])) and np.isfinite(cut).all()
   same(d['x'][:,12:].astype(cut.dtype),cut)
  start=end
 assert start==s.n
 z.pop('x',None)
 # Check component and exact-sequence assignments before any score analysis.
 seq=assets()[1]['seq_group'];domains=load_npz(REG/'full/pfam.npz').tocoo()
 for kind in ('sequence','family'):
  block=z[kind];assert block.shape==(AXIS,) and set(block)==set(range(4))
  assert len(np.unique(np.column_stack((seq,block)),axis=0))==len(np.unique(seq))
  if kind=='family':
   assert np.unique(domains.col*4+block[domains.row]).size==len(np.unique(domains.col))
  stats=info['strata'][kind]
  same(level(4,block),stats['proteins']);same(level(4,block[z['t']]),stats['events'])
  same(level(4,block[ids[truth==1]]),stats['hits'])
 return s,z,info

def selection(z,cf,mode,tf):
 n=len(z['ids']);ind=z['fold']==cf
 group=np.zeros(AXIS,'i4') if mode=='chemistry'else z[mode.split('_')[0]]
 # Associate every query with all calibration target blocks it measures.
 bins=np.zeros((n,4),bool);bins[z['q'],group[z['t']]]=True
 judged=bins.any(1);forbid=(group==tf) if mode!='chemistry'else np.zeros(AXIS,bool)
 train=judged&~ind
 if mode!='chemistry':train&=~bins[:,tf]
 selected=np.outer(train,np.ones(12,bool))
 selected[forbid[z['ids']]]=False
 held=group[z['ids'][ind]]==tf
 synchronous=(bins[:,tf]&(bins.sum(1)==1))[ind]
 assert not np.any(forbid[z['t'][train[z['q']]]])
 assert not np.any(forbid[z['ids'][selected]]) and not selected[ind].any()
 assert not np.any(train&~judged) and not selected[~judged].any()
 return ind,judged,train,selected,held,synchronous

def inspect_mask(z,info,mode,cf,tf):
 ind,judged,train,use,hold,sync=selection(z,cf,mode,tf)
 y=z['train_label'];tr=y[use];challenge=hold&judged[ind,None];test=y[ind][challenge]
 cols=[str(c)for c in z['columns']if mode!='family_dynamic'or c not in EXCLUDED]
 if mode=='family_dynamic':assert len(cols)+len(EXCLUDED)==len(z['columns'])
 secure=dict(panel=info['name'],mode=mode,query_fold=cf,protein_fold=tf,source=info['sha256'],columns=cols,
  selected=sha_array(use),queries=count(train),held_queries=count(ind),candidates=count(hold),synchronous=count(sync),
  rows=len(tr),measured=count(tr>=0),active=count(tr==1),held_targets_excluded=mode!='chemistry')
 key=dict(panel=info['name'],mode=mode,query_fold=cf,protein_fold=tf,
  queries_train=count(train),queries_test=count(ind&judged),events_test=count(ind[z['q']]) if mode=='chemistry'else count(ind[z['q']]&(z[mode.split('_')[0]][z['t']]==tf)),synchronous=count(sync))
 for kind,truth in [('train',tr),('test',test)]:
  a=count(truth==1);w=count(truth==0)
  key.update({kind+'_'+k:v for k,v in dict(candidates=len(truth),A=a,W=w,measured_rate=safe(a+w,len(truth)),
    A_rate=safe(a,len(truth)),fraction_A_given_measure=safe(a,a+w)).items()})
 key.update(shift_A_pp=100*(key['test_A_rate']-key['train_A_rate']),
  shift_signed_pp=100*(key['test_fraction_A_given_measure']-key['train_fraction_A_given_measure']),
  shift_A_ratio=safe(key['test_A_rate'],key['train_A_rate']))
 return secure,key,ind,challenge,sync

def preflight():
 rows=[];attestation={}
 for name in HELD:
  s,z,info=panel(name)
  guards=[]
  for mode in SCENARIOS:
   for cf in range(5):
    test=z['fold']==cf
    slots=np.zeros((count(test),12),'i4');whole=np.zeros(len(slots),'i4')
    for tf in range(1 if mode=='chemistry'else 4):
     guard,row,_,challenge,sync=inspect_mask(z,info,mode,cf,tf)
     slots+=challenge;whole+=sync
     guards.append(guard);rows.append(row)
    judged=level(s.n,z['q'])[test]>0
    assert not (whole>1).any() and not whole[~judged].any()
    same(slots,np.tile(judged[:,None],(1,12)))
    if mode=='chemistry':same(whole,judged)
  stamp(name,'mask audits',len(guards),'min training active',min(g['active']for g in guards))
  attestation[name]=dict(card=sha(PACK/(name+'.json')),sha256=info['sha256'],source=s.source,guards=guards)
  del s,z;gc.collect()
 CROSS.mkdir(parents=True,exist_ok=True)
 sc._save(CROSS/'fold_exposure.tsv',rows)
 logjson(CROSS/'preflight.json',dict(code=sha(Path(__file__)),axis=FULL,guard=GATE_SHA,labels='held recruitment only',
     exposure=sha(CROSS/'fold_exposure.tsv'),attestation=attestation))
if __name__=='__main__':preflight()
