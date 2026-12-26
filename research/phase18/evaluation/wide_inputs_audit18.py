"""Check the exact 184-slot nominee set, component isolation and training samples.

The two original dated development panels provide the only fitting outcomes.
The historical external panels are examined only for nomination opportunities.
No fitting code, predictions or private assays outside those panels are loaded.
"""
from matched_nominations18 import *
from crossed_inputs18 import panel as held_panel,PACK
from factorial18 import authenticated

INDEX=BASE/'ops/workstationWide1.json'
CERT='6dfbcc48e5c3c5bd165d616d68320c62f72846aed71308308b98a7efd7e6d89e'
def array_digest(v):
 return hashlib.sha256(np.packbits(v).tobytes()).hexdigest()

def physical(s):
 name=s.name
 assert sha(INDEX)==CERT
 refs=jread(INDEX)
 ref=GEOMETRY/'extras'/(name+'.npz')
 past=GEOMETRY/'slates'/(name+'.npz')
 for f in (ref,past,GEOMETRY/'indicators'/(name+'.npz')):
  assert refs['workstation/'+f.relative_to(BASE).as_posix()]=={'sha256':sha(f),'bytes':f.stat().st_size}
 source=jread(ref.with_suffix('.json'))
 assert source['outputs'][ref.relative_to(BASE).as_posix()]['sha256']==sha(ref)
 old=read_frozen(s,'slates/'+name)
 raw=load(ref,'ids','valid','score','fold','source_sha','axis_sha256','query_origin','rank','control_rank','controls','exclusive')
 req(raw['query_origin'],s.back);req(raw['fold'],s.fold if name in HELD else np.full(s.n,5))
 assert str(raw['axis_sha256'])==FULL and str(raw['source_sha'])==s.source
 extra=raw['ids'];valid=raw['valid'];req(valid,extra>=0);req(valid,raw['score']>0)
 assert extra.shape==(s.n,24) and not s.direct[extra[valid]].any()
 assert not ((~valid[:,:-1])&valid[:,1:]).any()
 extended=np.column_stack((old,extra))
 assert not s.direct[old].any()
 for start in range(0,s.n,512):
  rows=np.sort(extended[start:start+512],axis=1)
  assert not ((rows[:,1:]==rows[:,:-1])&(rows[:,1:]>=0)).any()
 # Independently filter donor-overlapping or padding entries, respecting the
 # original order of each provider. Check all 24 contact positions per query.
 proposals={k:read_frozen(s,'indicators/'+name if k=='contact'else f'controls/{name}_{k}')for k in SOURCES}
 fresh,available,budget=information_only(old,proposals)
 pick=first(24,fresh['contact'])
 i,j=np.nonzero(pick)
 req(i,np.nonzero(valid)[0]);req(proposals['contact'][i,j],extra[valid]);req(j+1,raw['rank'][valid])
 assert set(raw['controls'])=={'order','random','sequence'}
 req(raw['exclusive'],valid&~(raw['control_rank']>0).any(2))
 for k,key in enumerate(raw['controls']):
  align=raw['control_rank'][:,:,k]
  a,b=np.nonzero(align>0)
  req(proposals[str(key)][a,align[a,b]-1],extra[a,b])
 selection={};matched={}
 for key,ids in proposals.items():
  r=sc._pair_rank(ids,s.q,s.t);within=np.zeros_like(r);good=r>0
  within[good]=fresh[key][s.q[good],r[good]-1]
  selection[key]=first(24,within)
  matched[key]=first(np.minimum(budget[s.q],24),within)
 actual=sc._pair_rank(extra,s.q,s.t)
 req(selection['contact'],actual>0)
 exclusive=np.zeros(len(actual),bool);seen=actual>0
 exclusive[seen]=raw['exclusive'][s.q[seen],actual[seen]-1]
 exposure=dict(panel=name,source=s.source,fold=sha_array(raw['fold']),base=sha(past),extra=sha(ref),extra_card=sha(ref.with_suffix('.json')),
  support=int(valid.sum()),rows=s.n,full=int(valid.all(1).sum()),empty=int((~valid).all(1).sum()),matched_extra=int(np.minimum(budget,24).sum()),
  roster=sha_array(extended),prefix=sha_array(old[:,:12]))
 assert exposure['support']==source['proposals']and exposure['full']==source['full_24']
 return extended,selection,matched,exclusive,exposure

def opportunities(s,ids,proposals,matched,exclusive):
 raw,fold=original(s)
 available=~s.direct[raw[FIX]]
 r=sc._pair_rank(ids,s.q,s.t);b=first(12,r);u=first(160,r);wide=r>0
 req(wide,u|proposals['contact']);assert not (u&proposals['contact']).any()
 source={'first12':b,'first160':u,'deployed184':wide,'contact_exclusive':exclusive,
    'sequence24':u|proposals['sequence'],'union24':wide|proposals['sequence']}
 for key,hits in matched.items():source['matched_'+key]=u|hits
 scopes0=scopes(s,b)
 allrows=[];contrasts=[];axis=assets()[1]['acc']
 for scope,keep in scopes0.items():
  q,t,y=terms=s.q[keep],s.t[keep],s.y[keep]
  assert not s.direct[t].any()
  base={'vs12':b[keep],'vs160':u[keep]}
  for k,hit in source.items():
   row=metrics(s,scope,hit[keep],terms,available,k,base)
   allrows.append(row)
  for method in ['sequence','order','random']:
   d=matched['contact'][keep].astype('i4')-matched[method][keep]
   active=y==1;weak=y==0
   groups=s.component[q]if s.name in HELD else s.scaffold[q]
   result=dict(panel=s.name,scope=scope,test='contact',reference=method)
   for k,pick in [('A',active),('W',weak)]:
    if not pick.any():continue
    up=level(AXIS,t[pick],d[pick])
    v=d[pick];lo,hi=sc._cluster_boot(v[:,None],groups[pick],2400,7263)[:,0]
    result.update({k+'_'+key:z for key,z in dict(n=len(v),change=int(v.sum()),rate=v.mean(),lo=lo,hi=hi,
       targets_up=count(up>0),targets_down=count(up<0),change_no_lead=int(v.sum()-up.max())).items()})
   contrasts.append(result)
 return allrows,contrasts

def chemistry_flags(s):
 _,_,v,_=assets()
 ix=load(OUT/f'{s.name}_held.npz','ix')['ix'][s.back]
 uid=v['ids'][ix]
 keys=load(OUT/'donor_keys.npz','conn','neutral','hfp','scaffold')
 def code(k,fallback=False):
  arr=keys[k][uid]
  if fallback:arr=np.where(arr==b'',keys['conn'][uid],arr)
  return np.unique(arr,return_inverse=True)[1].ravel()
 fields=dict(connectivity=code('conn'),neutral=code('neutral',True),scaffold=code('scaffold',True),
             morgan=code('hfp'),component=s.component)
 for group in fields.values():
  assert len(np.unique(np.column_stack((s.fold,group)),axis=0))==len(np.unique(group))
 return fields

def sample(s,z,ids):
 # Regenerate the inclusion variates once per chemistry fold. Every recipient
 # block uses the same random schedule, with its forbidden rows removed first.
 n,k=ids.shape;assert k==184
 req(z['ids'],ids[:,:12]);req(z['fold'],s.fold)
 q=z['q'];t=z['t'];y=z['y'];family=z['family']
 usable=ids>=0;had=level(n,q)>0
 measured=np.zeros_like(usable);active=np.zeros_like(usable)
 a,b=np.where(ids[q]==t[:,None]);measured[q[a],b]=True;active[q[a],b]=y[a]==1
 req(np.where(measured[:,:12],active[:,:12].astype('i1'),-1),z['train_label'])
 assert count(measured)==len(a)
 chemical=chemistry_flags(s)
 results=[]
 for cf in range(5):
  test=s.fold==cf
  anchors=np.zeros(n,bool)
  candidates=np.flatnonzero(~test)
  idx=np.random.default_rng(86729+cf).choice(candidates,1536,replace=False)
  anchors[idx]=True
  assert not (anchors&test).any()
  random=np.random.default_rng(53341+cf*113).random((n,k),dtype='f')
  rule=measured|(random<.195);rule[:,:24]=True
  del random
  for block in range(4):
   permitted=had&~test&~anchors
   permitted[q[family[t]==block]]=False
   inside=usable&(family[ids]!=block)&permitted[:,None]
   truth=inside&rule
   chosen=truth.any(1)
   assert not (test[chosen]|anchors[chosen]).any()
   assert not np.any(family[ids[truth]]==block)
   assert not np.any((family[t]==block)&chosen[q])
   assert not np.any(inside&measured&~truth)
   fields={}
   for key,v in chemical.items():
    used=np.unique(v[chosen]);collide=np.isin(v,used)
    assert not collide[test].any()
    fields['train_shared_'+key]=count(collide&anchors)
   train_reports=s.study[chosen[s.q[s.report_pair]]];test_reports=s.study[test[s.q[s.report_pair]]]
   assert not np.intersect1d(train_reports,test_reports).size
   overlap=np.isin(s.study,train_reports)
   fields['train_shared_paper']=len(np.unique(s.q[s.report_pair[overlap&anchors[s.q[s.report_pair]]]]))
   row=dict(panel=s.name,held_fold=cf,pfam_block=block,train=count(chosen),positive=count(truth&active),measured=count(truth&measured),
    decisions=count(truth),test=count(test),anchors=count(anchors),anchor_hash=array_digest(anchors),sample_hash=array_digest(truth),
    held_queries_removed=count(had&~test&~anchors&~permitted),query_tested_candidates=count(usable[test]&(family[ids[test]]==block)),
    targets=sha(PACK/f'{s.name}.npz'),**fields)
   assert row['measured']>=250 and row['positive']>=40 and row['measured']-row['positive']>=40
   results.append(row)
  assert sum(row['query_tested_candidates']for row in results[-4:])==count(usable[test])
  stamp(s.name,'replayed fold',cf)
 return results

def main():
 authenticated()
 samples=[];scores=[];controls=[];profiles=[]
 for name in (*HELD,'offaxis','offaxis_natural','offaxis_c34_clean'):
  if name in HELD:s,z,_=held_panel(name,False)
  else:s=build(name)
  ids,extra,matched,exclusive,source=physical(s)
  rows,comparisons=opportunities(s,ids,extra,matched,exclusive)
  if name in HELD:samples+=sample(s,z,ids)
  scores+=rows;controls+=comparisons;profiles.append(source)
  stamp(name,'verified',source['full'],'complete 184 rows')
  del s,ids;gc.collect()
 assert len(samples)==40
 data=dict(samples=samples,scores=scores,controls=controls)
 proof={}
 for key,rows in data.items():
  path=H/f'wide_audit_{key}.tsv';sc._save(path,rows);proof[key]=sha(path)
 logjson(H/'wide_audit_inputs.json',dict(code=sha(Path(__file__)),inputs=profiles,sources=CERT,
  required=sha(H/'opportunity_sources.json'),guard=GATE_SHA,axis=FULL,outputs=proof))
if __name__=='__main__':main()
