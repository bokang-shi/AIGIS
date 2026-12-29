"""Batched Independent Prediction features for three signed candidate sources.

The common historical model is restricted to two alias-screened late
development populations. No classifier is fit, and no labels are opened.
"""
from alignment_launch18 import HERE,INPUT,ROOT,MAP,FULL,LAYOUT,LOCAL,BANK,THREADS,SLOT,log,atomic
from alignment_candidates18 import CandidateAlignment,FIELDS,COMMON,common
from alignment_runtime18 import check,digest,meta,read,AXIS,GUARD,residue,SCORES,encode,decode
import numpy as np
from pathlib import Path
import ast,argparse,os,time,json,sys,gc
CACHE=BANK/'common'
PLAN=HERE/'alignment_common_v2.json'
SOURCE_AXIS={'offaxis':(20327,'9dd2a0b9b201a9722ee9b812feef8969a4f0fc9f3d0f05daf38452d4691ec03f'),'supported_late':(20429,AXIS)}
DEFAULT=ROOT/('evaluation/alignment/common/local'if LOCAL else'publication/results/alignment_common')
POOL=('direct','shared','time_conditional')
DIRECT_PARTS=6
WORK=[('offaxis','direct',0,1),('offaxis','shared',0,1),('offaxis','time_conditional',0,1)]
WORK+=[('supported_late','direct',i,DIRECT_PARTS)for i in range(DIRECT_PARTS)]
FIELDS_CACHED=(*SCORES,*FIELDS[8:12])
def taps(path):
 """Collect the entire local Python dependency set before packaging."""
 frontier=[Path(path)];seen={}
 while frontier:
  file=frontier.pop()
  if file.name in seen:continue
  seen[file.name]=digest(file)
  for node in ast.walk(ast.parse(file.read_text(encoding='utf8'))):
   names=([node.module]if isinstance(node,ast.ImportFrom)else
       [k.name for k in node.names]if isinstance(node,ast.Import)else[])
   for name in names:
    if not name:continue
    dep=HERE/(name.split('.')[0]+'.py')
    if dep.is_file():frontier.append(dep)
 return seen
def committed(plan):
 check(digest(PLAN)==plan,'Delivery plan')
 z=meta(PLAN)
 check(z['axis']==AXIS and z['guard']==GUARD and z['bank']==COMMON and z['history']==328495,'Historical support')
 check(z['jobs']==[list(q)for q in WORK]and z['fields']==list(FIELDS_CACHED),'Pool or channel layout')
 for k,v in z['code'].items():check(digest(HERE/k)==v,k)
 check(digest(LAYOUT)==z['geometry'],'Biological projection')
 return z
def open_inputs(plan,name,method):
 check(name in ('offaxis','supported_late')and method in POOL and(method=='direct'or name=='offaxis'),'Approved populations only')
 item=plan['inputs'][name]
 packet=CACHE/item['offer'];check(digest(packet)==item['sha256'],'Candidate IDs')
 p=read(packet,'axis','guard','fit','origin','panel','panel_digest','chemistry_digest',method)
 for k,v in [('axis',AXIS),('guard',GUARD),('fit',COMMON),('panel',name),
           ('panel_digest',item['panel']),('chemistry_digest',item['features'])]:
  check(str(p[k])==v,k)
 origin=p['origin']
 check(origin.dtype==np.int32 and len(origin)==item['rows'] and (np.diff(origin)>0).all() and origin[0]>=0,'Row vector')
 check(residue(origin)==item['origin'],'Cohort mask changed')
 ids=p[method]
 check(ids.shape==(len(origin),112 if method=='direct'else 184)and ids.dtype==np.int16,'Proposal width')
 check(ids.min()>=0 and ids.max()<20429 and(np.diff(np.sort(ids,axis=1),axis=1)>0).all(),'Duplicate or invalid proposal')
 check(residue(ids)==item['hashes'][method],'Proposal hash')
 return origin,ids
def chemistry(plan,name,rows):
 item=plan['inputs'][name]
 evaldir=INPUT/'evaluation'
 panel=evaldir/(name+'.npz');feat=evaldir/(name+'_features.npz')
 check(digest(panel)==item['panel'] and digest(feat)==item['features'],'Panel or chemistry release changed')
 check(digest(evaldir/'publication_guard18.npz')==GUARD,'Publication veto')
 approved='conservative_'+name+'_query_keep'
 with np.load(evaldir/'publication_guard18.npz',allow_pickle=False)as z:check(z[approved][rows].all(),'Non-approved query')
 with np.load(panel,allow_pickle=False)as z:
  check((int(z['axis_size']),str(z['axis_sha256']))==SOURCE_AXIS[name],'Chemical panel source axis')
  five=z['five'][rows]
 with np.load(feat,allow_pickle=False)as z:
  check(str(z['panel_sha256'])==item['panel'],'Molecule order')
  graph=z['molecule'][rows]
 check(five.shape==(len(rows),5,256)and graph.shape==(len(rows),384),'Molecular representation')
 return five,graph
def filenames(root,slot):
 return Path(root)/f'parts/part{slot:02d}.npz',Path(root)/f'journal/part{slot:02d}.json'
def run(plan,slot,out,probe=0):
 started=time.monotonic()
 if not LOCAL:check(os.environ.get('PBS_JOBID')and os.getenv('AIGIS_X18_SCOPE')=='publication','PBS publication scope')
 check(1<=slot<=len(WORK)and 0<=probe<=384,'Unknown partition')
 cfg=committed(plan)
 name,method,index,total=WORK[slot-1]
 target,journal=filenames(out,slot)
 if journal.exists()and not probe:
  done=meta(journal)
  check(done['plan']==plan and done['slot']==slot and digest(target)==done['files'][target.relative_to(out).as_posix()],'Previous part changed')
  log(slot,'verified and skipped');return
 log(name,method,slot,'checking inputs')
 origin,all_ids=open_inputs(cfg,name,method)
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
