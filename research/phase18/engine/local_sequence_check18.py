"""Unsealed development assessment, downstream of immutable sequence models."""
from local_sequence_serve18 import *
from metric_light18 import performance
ARMS=('offaxis','supported_late')
SLATES=('sure','minimal_first','shield')
def cases(name,b):
 f,x=input_panel(name,b)
 a=read(locate('workstation/evaluation/alignment/common/screen/'+name+'/orders.npz'),'origin',*SLATES)
 i=a.pop('origin')
 assert len(i)==(2951 if name=='offaxis'else 45100)and (np.diff(i)>0).all()
 idx=torch.as_tensor(i,device=f.device).long()
 return (f[idx],x[idx]),i,np.concatenate([a[k]for k in SLATES],1)
def scoring(name,origin,risk):
 a=read(locate('eval/'+name+'.npz'),'q','t','y','acc','query_group')
 assert np.array_equal(a['acc'],registry()['acc'][a['t']])
 eligible=np.isin(a['q'],origin)
 if name=='offaxis':
  f=read(locate('eval/offaxis_identity.npz'),'identity_pair_keep','novel_pair_keep')
  eligible&=f['identity_pair_keep']
 assert len(np.unique(a['q'][eligible]))==(2651 if name=='offaxis'else 45100)
 assert a['y'][eligible].sum()==(1977 if name=='offaxis'else 43699)
 assert (risk[a['t'][eligible]]==(name=='offaxis')).all()
 masks=dict(all=eligible)
 if name=='offaxis':
  exclude=np.isin(a['q'],a['q'][a['acc']=='Q08211'])
  k='no_earlier_target_or_chemical'
  strict=read(locate('eval/novelty18.npz'),k)[k]
  masks.update(others=eligible&~exclude,hard=eligible&~exclude&strict&f['novel_pair_keep'])
 inv=np.full(len(a['query_group']),-1);inv[origin]=np.arange(len(origin))
 a['q']=inv[a['q']];a['query_group']=a['query_group'][origin]
 return a,masks
def summarize(arm,out,origin,risk,slate):
 a,masks=scoring(arm,origin,risk);q=a['q'];results=[]
 for key,z in out.items():
  if not key.endswith('_ids'):continue
  kind=key[:-4]
  unsupported=kind.startswith(('first','transfer_'));known=kind.startswith(('known','direct_'))
  if unsupported and arm!='offaxis'or known and arm!='supported_late':continue
  group='first_only'if unsupported else 'known_only'if known else 'open'
  assert (0<=z).all()and (z<N).all()
  if group!='open':assert (risk[z]==unsupported).all()
  for part,keep in masks.items():
   ref=slate[q[keep],10:20]
   pred=z[q[keep]];truth=a['t'][keep,None]
   inds=np.unique(q[keep])
   met,_,_=performance(a,keep,z[:,:10])
   assert len(z)==len(origin)
   hits=(pred==truth)
   assert np.max(hits.sum(1))<=1
   extra={}
   for k in (10,32,64,184):
    if z.shape[1]<k:continue
    member=hits[:,:k].any(1);novel=member&~(ref==truth).any(1)
    positive=a['y'][keep]==1
    extra['active_'+str(k)]=int((member&positive).sum())
    extra['weak_'+str(k)]=int((member&~positive).sum())
    extra['proteins_'+str(k)]=len(np.unique(truth[member&positive]))
    extra['outside_early_A_'+str(k)]=int((novel&positive).sum())
    extra['outside_early_W_'+str(k)]=int((novel&~positive).sum())
   assert met['active_hits']==extra['active_10']
   results.append(dict(panel=arm,subset=part,universe=group,ranking=kind,
       first_rate=float(risk[z[inds,0]].mean()),slots=float(risk[z[inds,:10]].sum(1).mean()),
       **met,**extra))
 return results
def output_files(mode,seed):
 key=mode+'_'+str(seed)
 return 'local_sequence_score_'+key,ROOT/'pred'/key,F/'local_seq'/key
def spec():
 return dict(version={k:sha(Path(__file__).with_name(k))for k in (
 'competition_serve18.py','local_sequence_serve18.py','local_sequence_check18.py','metric_light18.py')},
   axis=AXIS,slates=list(SLATES),fields=['observed','structural','regional','sign','exposure','z','combination'],
   conditional=['sign_residual','endpoint0','endpoint1','endpoint2'])
@torch.inference_mode()
def predict(mode,seed,dev,probe=False):
 config=protocol(mode,seed);tag,path=place(mode,seed)
 done_name,root,report=output_files(mode,seed)
 if not probe:
  fit=verified(tag);assert fit['cfg']==config
  if(J/(done_name+'.json')).is_file():
   rec=verified(done_name)
   assert rec['source']==sha(J/(tag+'.json'))and rec['spec']==spec();return
 material=registry_data(probe)
 b=tensors(material,dev,training=False);ref=history(material,b,128 if probe else 4096)
 inputs={name:cases(name,b)for name in (ARMS[:1]if probe else ARMS)}
 net=Learner(mode).to(dev).eval()
 ledgers=[];arts=[];checks={}
 for step in ([0]if probe else config['keep']):
  start=time.time()
  if not probe:
   data=restore(path/f'e{step}.pt',dev)
   assert data['step']==step and data['cfg']==config;net.load_state_dict(data['model'])
  e=prepare_engine(net,b,material,ref)
  for name,(features,origin,slate)in inputs.items():
   # Forward pass before reading outcome labels. Record any numerical
   # changes under permutations instead of dropping affected rows.
   check=check_order(e,features)
   depth=184 if name=='offaxis'else 32
   out=forward(e,features,depth=depth,slate=slate)
   stop=time.time()
   record=summarize(name,out,origin,material['risk'],slate)
   for v in record:ledgers.append(dict(model=mode,epoch=step,**v))
   stamp(mode,name,step,round(stop-start,2),
     [(r['ranking'],round(float(r['map10']),5),r['active_hits'],r['weak_hits'],r['active_proteins'])
      for r in record if r['subset']=='all'and r['ranking']in('unrestricted','first_activity','first_combination','first_calibrated','known_activity')],check)
   if not probe and (name=='offaxis'or step in (6,18)):
    p=root/(name+'_'+str(step)+'.npz')
    # Dense intermediate scores are regenerable. Keep only top lists,
    # per-query measurements of the three common slates and margins.
    save(p,origin=origin,slates=slate.astype('i2'),**out);arts.append(p)
   checks[name+'_'+str(step)]=dict(order=check,elapsed=stop-start)
   del out
  del e
 if probe:return
 table(report.with_suffix('.tsv'),ledgers)
 done(done_name,[*arts,report.with_suffix('.tsv')],source=sha(J/(tag+'.json')),checks=checks,
      inputs=USED,spec=spec(),config=config,peak_gpu_mb=int(torch.cuda.max_memory_allocated()/2**20))
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--mode',choices=MODES,default=None);a.add_argument('--probe',action='store_true')
 a.add_argument('--seed',type=int,default=DEFAULT)
 args=a.parse_args();setup('cuda');assert not LOCAL or args.probe
 torch.manual_seed(67541)
 predict(args.mode or MODES[SLOT-1],args.seed,'cuda',args.probe)
if __name__=='__main__':main()

