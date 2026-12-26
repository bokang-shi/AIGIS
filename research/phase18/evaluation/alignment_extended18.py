"""Separate release for the deeper projected-candidate series on supported molecules."""
from alignment_batch18 import *
from alignment_batch18 import committed as earlier
UPSTREAM='dca8f8cf15d56f15af43e03ab5f25cd79a506158837e5b9760c6132231e73b16'
PROOF=HERE/'alignment_wide.json'
DEFAULT=ROOT/('evaluation/alignment/common/local_wide'if LOCAL else'publication/results/alignment_wide')
WORK=[('supported_late',k,j,6)for k in ('shared','time_conditional')for j in range(6)]
def extension(plan):
 old=earlier(UPSTREAM)
 check(digest(PROOF)==plan,'Extended input signature')
 z=meta(PROOF)
 for k,v in [('upstream',UPSTREAM),('axis',AXIS),('guard',GUARD),('packet',old['packet']),('jobs',[list(k)for k in WORK])]:
  check(z[k]==v,k)
 for k,h in z['code'].items():check(digest(HERE/k)==h,k)
 z['inputs']=old['inputs']
 return z
def wide_inputs(cfg,method):
 item=cfg['wide']
 f=(ROOT/'publication/results/timeline'if LOCAL else CACHE)/item['file']
 check(digest(f)==item['sha256'],'Deeper receiver candidate packet')
 with np.load(f,allow_pickle=False)as p:
  ix=p['origin'].astype('i4');ids=p[method]
  check(set(p.files)=={'origin','shared','time_conditional'},'Challenge identity')
 check(residue(ix)==cfg['inputs']['supported_late']['origin']and len(ix)==45100,'Cohort order')
 check(ids.shape==(len(ix),184)and ids.dtype==np.int16 and residue(ids)==item['hashes'][method],'Proposal shape')
 check(ids.min()>=0 and ids.max()<20429 and(np.diff(np.sort(ids,axis=1),axis=1)>0).all(),'Invalid index')
 return ix,ids
def run(plan,slot,out,probe=0):
 started=time.monotonic()
 if not LOCAL:check(os.environ.get('PBS_JOBID')and os.getenv('AIGIS_X18_SCOPE')=='publication','PBS publication scope')
 check(1<=slot<=len(WORK)and 0<=probe<=384,'Unknown partition')
 cfg=extension(plan)
 name,method,index,total=WORK[slot-1]
 target,journal=filenames(out,slot)
 if journal.exists()and not probe:
  done=meta(journal)
  check(done['plan']==plan and done['slot']==slot and digest(target)==done['files'][target.relative_to(out).as_posix()],'Previous part changed')
  log(slot,'verified and skipped');return
 log(name,method,slot,'checking inputs')
 origin,all_ids=wide_inputs(cfg,method)
 part=np.array_split(np.arange(len(origin),dtype='i4'),total)[index]
 if probe:part=part[:probe]
 rows=origin[part];ids=all_ids[part]
 five,graph=chemistry(cfg,name,rows)
 direct=method=='direct'
 model=CandidateAlignment(CACHE,cfg['packet'],MAP,FULL,LAYOUT,'common',name,threads=THREADS,
    unsupported=not direct,direct_projection=direct)
 check(((model.group[ids]==2)==direct).all(),'Unsupported versus direct pool')
 log(name,method,slot,len(part),'ready',round(time.monotonic()-started,2))
 scores=np.empty((*ids.shape,len(SCORES)),'i1')
 own=np.empty((*ids.shape,4 if direct else 0),'f2')
 observed=np.zeros(ids.shape,bool)
 maximum=drift=0.
 for a in range(0,len(part),192):
  h=slice(a,a+192)
  values=model.score(five[h],graph[h],ids[h])
  if not a:
   sample=np.array([0,min(2,len(values)-1),0,len(values)-1,0,0])
   cols=np.r_[len(values[0])-1,5,0,2,5,4,1]
   altered=ids[h][sample][:,cols].copy();altered[:,-1]=-1
   repeat=model.score(five[h][sample],graph[h][sample],altered,batch=3)
   drift=float(np.max(np.abs(values[sample][:,cols[:-1]]-repeat[:,:-1])))
   check(drift<1.e-4 and not repeat[:,-1].any(),'Row or candidate dependence')
   if not direct:
    upstream=model.evaluate(five[h][sample],graph[h][sample],ids[h][sample])
    maximum=float(np.max(np.abs(upstream-values[sample,:,:8])))
    check(maximum<1.e-4,'Older scorer differs')
   log(name,method,slot,'batch parity',drift,maximum,round(time.monotonic()-started,2))
  scores[h]=encode(values[:,:,:8]);observed[h]=values[:,:,-1]>0
  if direct:own[h]=values[:,:,8:12]
  if (a//192+1)%12==0:log(name,method,slot,'progress',a+len(values),round(time.monotonic()-started,2))
 # Direct donors with only conflicting historical responses carry no learned
 # evidence. Keep the integrity mask distinct from their direct support.
 check((observed|direct).all()and np.isfinite(own).all(),'Incomplete scores')
 info=dict(panel=name,method=method,part=index,partitions=total,slot=slot,rows=len(rows),origin=residue(rows),
    ids=residue(ids),axis=AXIS,guard=GUARD,packet=cfg['packet'],plan=plan,direct=direct,mask=residue(observed),
    scores=residue(scores),own=residue(own)if direct else None,skipped=int((~observed).sum()),
    elapsed=round(time.monotonic()-started,2),batch_change=drift,comparison=maximum,
    clipped=np.sum(np.abs(scores)==127,axis=(0,1)).tolist(),kernel=model.signature if not direct else model.direct_basis)
 if probe:log(slot,'PROBE',json.dumps(info));return
 check(not target.exists(),'Uncommitted artifact remains')
 atomic(target,lambda f:np.savez_compressed(f,fields=np.array(FIELDS_CACHED),ids=ids,origin=rows,index=part,
    scores=scores,own=own,observed=observed,panel=name,method=method,axis=AXIS,guard=GUARD,packet=cfg['packet'],plan=plan))
 info.update(job=os.getenv('PBS_JOBID','local'),release=os.getenv('REL','local'),
    utc=time.strftime('%FT%TZ',time.gmtime()),bytes=target.stat().st_size,
    files={target.relative_to(out).as_posix():digest(target)})
 atomic(journal,lambda f:f.write((json.dumps(info,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()))
 log(slot,'COMMITTED',info['rows'],info['bytes'],info['elapsed'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--plan',required=True)
 p.add_argument('--slot',type=int,default=SLOT);p.add_argument('--probe',type=int,default=0)
 p.add_argument('--output',type=Path,default=DEFAULT)
 o=p.parse_args()
 run(o.plan,o.slot,o.output,o.probe)
