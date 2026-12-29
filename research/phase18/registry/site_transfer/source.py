"""Retrospective human-only contact archive. No activity panels or test chemistry."""
from pathlib import Path
import sys,collections,json,math,itertools,time,gc
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from core import *
from scipy import sparse
from types import SimpleNamespace as NS
OUT=Z/'site_transfer';S=Z.parent;F=Z/'full';V=Z/'geometry/contact23/verified'
CHEM=S/'chemistry/contact23';OLD=S/'chemistry/nov2023/annotation23.npz';G=Z/'geometry/align'
AX='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
BANK=CHEM/'templates.npz';RECORD=CHEM/'template_sites.tsv'
PINS={
 BANK:'b4bae69e82d94db11f968f282d588a01a12fe68be3c415edc1ba194fb79f612a',
 RECORD:'eaab9cf5c9e0fc0f6fe1ea45010dc4c22e450aebb30e2da2b2fa790a62fd2e08',
 V/'screen.json':'4e666b25df0a940aed017473d0df085cb7a3bc9fc22a32d2081b072f459b5b39',
 OLD:'87989ad370a8c5d6c370eb4f566a743f800cf0d872fa25c80a73d870cd085a74',
 F/'axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad',
 F/'pfam_meta.npz':'c5e7947075c27ec5b8cfcff4b952ed879d2445f4af6f535ae871bd944ab4b193',
 F/'pfam_fragments.npz':'4f0f637847326ed7fe1f7ae8f3fe3798f3272500ec7594a162671db02709aba8',
 F/'reviewed.fasta':'3e3253a112654300eeee7eaae4f2fc93cb8f36f3bb6666beae298eac1a9a9afa',
 G/'letters.npz':'f60d42d5a35bf55373c5b9fca769be60965ffe91084dc8263296fbf4cce64d95',
 G/'anchor_xyz.npz':'7e8682f0c785d60a9862c7e2990f79e85d6057d540cecb182e34f9640d2f83bc'}
N=20429;I=np.arange(N,dtype='i4')
def save(p,**v):
 part=tmp(p)
 with part.open('wb')as f:np.savez_compressed(f,**v)
 part.replace(p)
def load(p):return json.loads(p.read_bytes())
def check(p):
 v=load(p.with_suffix('.json'));assert v['axis']==AX and v['digest']==sha(p),p
 return v
def axis():
 p=F/'axis.npz';assert sha(p)==PINS[p]
 x=read(p,'acc','length','seq_group','seq_sha256','axis_sha256','t')
 assert str(x['axis_sha256'])==AX and len(x['acc'])==N
 return NS(**x)
def historical(x):
 a=read(OLD,'axis_sha256','acc','row','col','covered','groups','group_names','tags','sequence_changed')
 assert str(a['axis_sha256'])==AX and np.array_equal(a['acc'],x.acc)
 i=a['row'];j=a['col'];known=a['covered']&~a['sequence_changed']
 assert known[i].all()
 names=a['group_names'][a['groups']]
 return a,i,j,names,known
def domains(x):
 a,i,j,names,available=historical(x)
 old=(names[j]=='Pfam')
 p=read(F/'pfam_fragments.npz','row','column','start','end','coordinate_system','axis_sha256')
 q=read(F/'pfam_meta.npz','acc','axis_sha256','names')
 assert str(q['axis_sha256'])==str(p['axis_sha256'])==AX and np.array_equal(q['acc'],x.acc)
 assert str(p['coordinate_system'])=='zero-based half-open'
 basis={k:i for i,k in enumerate(q['names'])}
 lookup=np.array([basis.get(k.removeprefix('Pfam:'),-1)for k in a['tags']],'i4')
 d=lookup[j[old]];r=i[old];good=d>=0
 oldcode=r[good].astype('i8')*len(basis)+d[good]
 ok=np.isin(p['row'].astype('i8')*len(basis)+p['column'],oldcode)
 spans=[[] for _ in I]
 for t,k,b,e in zip(*[p[key][ok]for key in ('row','column','start','end')]):
  assert 0<=b<e<=x.length[t]and available[t]
  spans[t].append((int(k),int(b),int(e)))
 return spans,available
def inventory():
 for k,h in PINS.items():assert sha(k)==h,k
 x=axis();spans,available=domains(x)
 screen=load(V/'screen.json');c=CHEM/'confirmation.npz';p=V/'qualification.npz'
 assert screen['bank']==PINS[BANK]and screen['files'][p.name]==sha(p)and screen['confirmed']==sha(c)
 b=read(BANK,'recipient','entity','axis_sha256','ccd')
 h=read(p,'recipient','entity','event','admit','strict','unique','disjoint','fold','train','axis_sha256','sha')
 v=read(c,'release','approved','sites','bank','axis')
 assert str(v['axis'])==str(h['axis_sha256'])==str(b['axis_sha256'])==AX
 assert str(v['sites'])==PINS[RECORD]and str(v['bank'])==str(h['sha'])==PINS[BANK]
 keep=h['admit'][0]
 assert keep.sum()==10069 and np.array_equal(h['recipient'],b['recipient'])and np.array_equal(h['entity'],b['entity'])
 r=h['recipient'];u=h['entity'];idx=h['event']
 assert np.all(v['approved'][keep[idx]])and h['unique'][h['strict']].all()
 assert all('1900-01-01'<k<='2023-12-31'for k in v['release'][keep[idx]])
 assert not set(b['ccd'][u[keep]])&set(screen['excluded'])
 assert available[r[keep]].all()
 events=collections.defaultdict(list);rows=list(tsv(RECORD))
 assert len(idx)==len(rows)
 for j in np.flatnonzero(h['strict']):
  z=rows[j];k=int(idx[j]);position=tuple(sorted(map(int,z['positions'].split(','))))
  assert len(position)==len(set(position))and min(position)>=0 and max(position)<x.length[r[k]]
  assert int(z['row'])==r[k]and keep[k]
  events[k].append(position)
 assert np.array_equal(sorted(events),np.flatnonzero(keep))
 # Retain one real observed site per pair. Choose the observed set with
 # greatest average overlap among distinct registrations. This uses only
 # observations of the same receptor–entity pair.
 sequences=read(G/'letters.npz','offset','position','mask','axis_sha256','acc')
 assert str(sequences['axis_sha256'])==AX and np.array_equal(sequences['acc'],x.acc)
 f=sequences['offset'];site=[];domain=[];nreg=[];ns=[];covered=[]
 reciprocal=collections.defaultdict(set)
 for t,a in enumerate(spans):
  for k,b0,e0 in a:reciprocal[k].add(t)
 keys=np.flatnonzero(keep)
 cov=np.zeros(N,'?');anchor=np.zeros(N,'?');links=0
 for k in keys:
  possibilities=sorted(set(events[k]));sets=[set(pos)for pos in possibilities]
  def quality(j):
   a=sets[j]
   return sum(len(a&b0)/len(a|b0)for b0 in sets),len(a),-j
  idx0=max(range(len(sets)),key=quality)
  pos=possibilities[idx0];site.append(pos);nreg.append(len(possibilities))
  t=r[k];coords=set(sequences['position'][f[t]:f[t+1]])
  n=len(coords&sets[idx0]);ns.append(len(pos));covered.append(n)
  valid=[]
  for a,b0,e0 in spans[t]:
   target=sum(b0<=q<e0 for q in pos)
   if target>=max(4,.5*len(pos)):valid.append((a,b0,e0,target))
  domain.append(valid)
  possible=set().union(*(reciprocal[a]for a,*_ in valid))if valid else set()
  if possible:
   receivers=np.array(sorted(possible));receivers=receivers[x.seq_group[receivers]!=x.seq_group[t]]
   cov[receivers]=True;links+=len(receivers)
   if n>=max(4,.5*len(pos)):anchor[receivers]=True
 flat=np.array(list(itertools.chain.from_iterable(site)),'i4')
 values=np.array(list(itertools.chain.from_iterable(domain)),'i4')
 ptr=np.r_[0,np.cumsum(ns)].astype('i4');dp=np.r_[0,np.cumsum(list(map(len,domain)))].astype('i4')
 src=[*PINS,c,p,HERE/'source.py'];sav=OUT/'sites.npz'
 save(sav,idx=keys.astype('i4'),recipient=r[keep],entity=u[keep],axis=AX,offset=ptr,positions=flat,pointer=dp,
     domains=values,observed=np.isin(I,r[keep]),archive=available,variants=nreg,disjoint=h['disjoint'][0,keep],
     anchored=covered,has_domain=cov,has_anchor=anchor&sequences['mask'])
 good=np.array(covered)>=np.maximum(4,.5*np.array(ns));linked=np.diff(dp)>0;obs=np.isin(I,r[keep])
 stats=dict(pairs=len(keys),recipients=int(obs.sum()),entities=len(np.unique(u[keep])),source_registrations=int(h['strict'].sum()),
    multi=int((np.array(nreg)>1).sum()),disjoint=int(h['disjoint'][0,keep].sum()),latest=max(v['release'][keep[idx]]),
    domain_pairs=int(linked.sum()),domain_donors=len(np.unique(r[keep][linked])),nominated=int(cov.sum()),
    pure_nominated=int((cov&~obs).sum()),pairs_with_anchors=int(good.sum()),nominated_anchors=int((anchor&sequences['mask']).sum()),
    pure_anchor=int((anchor&sequences['mask']&~obs).sum()),domain_and_anchor_pairs=int((linked&good).sum()),
    segment_support=int(links),coverage_quartiles=np.quantile(np.array(covered)/np.array(ns),[.25,.5,.75]).tolist())
 dump(sav.with_suffix('.json'),dict(axis=AX,sources=files(src),digest=sha(sav),counts=stats,
      provenance='Contacts and Pfam identity through 2023. Exact sequence agreement. Domain spans and predicted C-alpha traces from the modern retrospective archive.'))
 print(stats,flush=True)
if __name__=='__main__':inventory()

