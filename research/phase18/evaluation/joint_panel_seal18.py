"""Build a private assay-blind baseline packet and a separate evaluation-only file."""
from joint_broad_stats18 import *
from rank_contrasts18 import clusters
import joint_panel_bank18 as data
PACK=DEST/'scorecard'
VIEWS={'offaxis':('identity','no_leader','hard','hard_no_leader','new_scaffold','strict_excluded'),
       'supported_late':('identity','rare','new_scaffold')}
def verify_file(path,arrays):
 if path.exists():
  old=data.read(path)
  assert old.keys()==arrays.keys()
  for k,v in arrays.items():np.testing.assert_array_equal(old[k],v)
 else:data.write(path,**arrays)
 return sha(path)
def make():
 spec=protocol()
 for k in ('summary','bands','paired'):verify_report(k,spec)
 a=remote(materials())
 f=data.custody(('registration','peers','axis'),True)
 acc=data.read(f['axis'],'acc')['acc']
 assert hashlib.sha256(('\n'.join(acc)+'\n').encode()).hexdigest()==AXIS
 source=cohorts(a)
 registers={'known':a.known,'orient':a.query.astype('i2')}
 truth={'acc':acc}
 info={}
 for j,(name,scopes)in enumerate(VIEWS.items()):
  r=source[name];s=r.s;keep=r.scope['identity']
  q=r.reverse[s.q[keep]];t=s.t[keep];y=s.y[keep]
  assert np.array_equal(a.origin[q],s.q[keep])and(a.sources[q]==j).all()
  assert len(q)==len(np.unique(q.astype('i8')*20429+t))
  index=np.full(len(keep),-1,'i4');index[keep]=np.arange(len(q))
  rp=index[s.report_pair]
  present=rp>=0
  pair=rp[present]
  # Use anonymised paper membership only in the downstream evaluator.
  _,paper=np.unique(s.study[present],return_inverse=True)
  pair,paper=np.unique(np.stack([pair,paper.ravel()]),axis=1)
  assert len(np.unique(pair))==len(q)
  local=dict(q=q.astype('i4'),t=t.astype('i2'),y=y.astype('i1'),event=pair.astype('i4'),paper=paper.astype('i4'))
  profile={}
  for k in scopes:
   mask=r.scope[k];assert not(mask&~keep).any()
   region=mask[keep];assert region.any()
   ids=clusters(s,mask)[s.q[keep]]
   local['scope_'+k]=region
   local['component_'+k]=ids.astype('i4')
   profile[k]=dict(pairs=int(region.sum()),queries=len(np.unique(q[region])),
      active=int(y[region].sum()),proteins=len(np.unique(t[region&(y==1)])),positive=len(np.unique(q[region&(y==1)])))
  truth.update({name+'_'+k:v for k,v in local.items()})
  info[name]=profile
 PACK.mkdir(exist_ok=True,parents=True)
 receipts={k:verify_file(PACK/(k+'.npz'),v)for k,v in [('independent',registers),('evaluation',truth)]}
 card=dict(stage='private development, evaluator only',axis=AXIS,guard=GUARD,fields=list(FIELDS),files=receipts,
   roles=info,screen=spec,binding={k:sha(DESTINATION/k)for k in ('summary.json','bands.json','paired.json')},
   source=sha(data.SPEC),script=sha(Path(__file__)),source_guard=sha(f['registration']))
 p=PACK/'packet.json'
 if p.exists():assert data.jsonread(p)==card
 else:data.write(p,card)
 print('frozen',sha(p),receipts,sum(f.stat().st_size for f in PACK.glob('*')))
 print(info)
if __name__=='__main__':make()
