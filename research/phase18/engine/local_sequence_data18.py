"""Human assay records, residue sequences and historical binding-site witnesses.

Small on-disk manifests pin the inputs. Protein identity is used for alignment
and likelihood denominators only. No supplied query label enters prepare().
"""
from paths18 import *
from functools import lru_cache
from types import SimpleNamespace
from collections import Counter
N=20429;NEAR=64;GENERAL=128;K=17;WIDTH=NEAR+GENERAL
H=R if LOCAL else R/'workstation'
ORIGINS=dict(registry=A,training=D,bio=B,workstation=H,eval=I/'evaluation')
SEED=588721
ROOT=O/'local_seq'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
CONTRACT=Path(__file__).with_name('local_sequences18.json')
PINS=load(CONTRACT)
USED={}
@lru_cache(None)
def locate(key):
 section,name=key.split('/',1)
 f=ORIGINS[section]/name
 if not f.is_file()and not LOCAL and section=='eval':f=H/'evaluation'/name
 assert sha(f)==PINS[key],key
 USED[key]=PINS[key]
 return f
def registry():
 tab=read(locate('registry/full/axis.npz'),'acc','length','seq_sha256','axis_sha256','legacy_to_row')
 assert str(tab['axis_sha256'])==AXIS and len(tab['acc'])==N
 return tab
def corpus(tab):
 alpha=' ACDEFGHIKLMNPQRSTVWYXUOBJZ'
 entries=[];names=[]
 for line in locate('registry/full/reviewed.fasta').read_text('utf8').splitlines():
  line=line.strip()
  if line.startswith('>'):
   names.append(line[1:].split()[0]);entries.append('')
  else:entries[-1]+=line
 assert np.array_equal(tab['acc'],names)
 assert np.array_equal(tab['length'],[len(s)for s in entries])
 assert np.array_equal(tab['seq_sha256'],[hashlib.sha256(s.encode()).hexdigest()for s in entries])
 codes=np.array([alpha.find(chr(i))for i in range(256)])
 seq=codes[np.frombuffer(''.join(entries).encode(),dtype='u1')]
 assert seq.min()>=1 and seq.max()<=26
 return seq.astype('u1'),alpha
def anchors(tab):
 src='workstation/chemistry/contact23/'
 b=read(locate(src+'templates.npz'),'recipient','entity','fp','axis_sha256','frequency')
 v=read(locate(src+'confirmation.npz'),'approved','release','bank','axis')
 q=read(locate('workstation/registry/geometry/contact23/verified/qualification.npz'),
        'admit','event','strict','recipient','entity','axis_sha256','sha')
 assert str(v['axis'])==str(b['axis_sha256'])==str(q['axis_sha256'])==AXIS
 assert str(v['bank'])==str(q['sha'])==PINS[src+'templates.npz']
 assert all(np.array_equal(q[k],b[k])for k in ('entity','recipient'))
 valid=q['admit'][0];sel=np.flatnonzero(valid)
 assert len(sel)==10069 and np.all(v['approved'][valid[q['event']]])
 cx=np.full(len(valid),-1,'i4');cx[sel]=np.arange(len(sel))
 regions=[set()for _ in sel];receptors=b['recipient'][sel];ligands=b['entity'][sel]
 events=0
 with open(locate(src+'template_sites.tsv'),encoding='utf8')as h:
  for j,e in enumerate(csv.DictReader(h,delimiter='\t')):
   target=int(e['row']);c=int(e['reference']);i=q['event'][j]
   assert b['recipient'][i]==target and b['entity'][i]==c
   if not (valid[i]and q['strict'][j]):continue
   assert v['approved'][j]and '1900-01-01'<str(v['release'][j])<'2024-01-01'
   r=[int(s)for s in e['positions'].split(',')]
   assert min(r)>=0 and max(r)<tab['length'][target]
   regions[cx[i]].update(r);events+=1
 assert j+1==len(q['event'])and events==28028 and all(regions)
 targets=np.unique(receptors);assert len(targets)==1412
 slots=np.full((N,NEAR),-1,'i4');hit=np.zeros((len(sel),NEAR),bool)
 # Cover distinct sites first. A widely studied protein is not allowed
 # extra positions. Ties are resolved by reference coordinate along the chain.
 for t in targets:
  ids=np.flatnonzero(receptors==t)
  mass=Counter()
  for k in ids:mass.update({j:1./len(regions[k])for j in sorted(regions[k])})
  labels=np.asarray(sorted(mass),dtype='i4')
  if len(labels)>NEAR:
   importance=np.array([mass[j]for j in labels]);chosen=[]
   # Greedy site coverage, followed by spreading over the union.
   for k in ids[np.argsort([len(regions[k])for k in ids],kind='stable')]:
    local=regions[k]
    if not any(j in local for j in chosen):
     chosen.append(min(local,key=lambda j:(-mass[j],j)))
     if len(chosen)==NEAR:break
   dist=np.abs(labels[:,None]-np.asarray(chosen)).min(1)
   while len(chosen)<NEAR:
    score=np.sqrt(importance)*np.minimum(dist,8)
    pos=int(labels[np.argmax(score)])
    chosen.append(pos);dist=np.minimum(dist,np.abs(labels-pos))
   labels=np.asarray(sorted(chosen),'i4')
  assert len(np.unique(labels))==len(labels)
  slots[t,:len(labels)]=labels
  for k in ids:hit[k,:len(labels)]=np.isin(labels,list(regions[k]))
 assert hit.any(1).mean()>.998
 return dict(binding_centres=slots,contact_rows=receptors,entity=ligands,interface=hit,
  register=sel.astype('i4'),fp=b['fp'],contact_frequency=np.bincount(ligands,minlength=len(b['fp'])).astype('i4'))
def assay(tab):
 c=read(locate('workstation/registry/date/deploy/common_training.npz'),'tr','guard','tr_digest')
 a=read(locate('bio/study.npz'),'i','t','doc','y')
 guard=read(locate('eval/publication_guard18.npz'),'conservative_veto_chem17','conservative_keep17')
 assert str(c['guard'])==PINS['eval/publication_guard18.npz']
 tr=c['tr'];assert guard['conservative_keep17'][tr].all()and len(tr)==328497
 tr=tr[guard['conservative_veto_chem17'][tr]];assert len(tr)==328495
 d=read(locate('eval/assay_training.npz'),'row17','i','px','y','ep','continuous_ok','study_sha256','train_offaxis_late')
 assert str(d['study_sha256'])==PINS['bio/study.npz']and np.array_equal(a['i'][d['row17']],d['i'])
 cont=d['continuous_ok']&d['train_offaxis_late']
 assert np.array_equal(a['y'][d['row17']],d['y'])and np.isin(d['ep'],[0,1,2]).all()
 # Collapse all historical repeats of a ligand-protein pair. Conflicting
 # response signs supply a report but no binary or quantitative target.
 m=a['i'][tr];r=tab['legacy_to_row'][a['t'][tr]];y=a['y'][tr]
 assert m.min()>=0 and r.min()>=0 and np.isin(y,[0,1]).all()
 pair=m.astype('i8')*N+r
 u,ix=np.unique(pair,return_inverse=True);ix=ix.ravel()
 qry=(u//N).astype('i4');target=(u%N).astype('i4')
 hit=np.bincount(ix,weights=y);n=np.bincount(ix)
 signal=np.select([hit==n,hit==0],[1,0],-1).astype('i1')
 # A single historical edge can have multiple quantitative observations.
 # Aggregate replicates within endpoint and pair, never across endpoints.
 remap=np.full(len(a['i']),-1,'i4');remap[tr]=ix
 dst=remap[d['row17']]
 ok=cont&(dst>=0)
 assert np.isfinite(d['px'][ok]).all()
 loc=dst[ok]*3+d['ep'][ok]
 c=np.bincount(loc,minlength=3*len(u))
 value=(np.bincount(loc,weights=d['px'][ok],minlength=len(c))/c.clip(1)).reshape(-1,3)
 available=(c.reshape(-1,3)>0)&(signal[:,None]>=0);value[~available]=0.
 # Repeated reports, chemical series and popular receptors do not all
 # carry independent information. Preserve one exposure count per pair.
 count=np.bincount(r,minlength=N)
 size=np.bincount(a['doc'][tr]);size=np.bincount(ix,weights=size[a['doc'][tr]])/n
 w=(count[target]+25.)**-.23*(size+20.)**-.24;w/=w.mean()
 risk=read(locate('workstation/publication/results/horizon/2023_05/early.npz'),'risk')['risk']
 assert np.array_equal(count==0,risk)and risk.sum()==18836
 return dict(assay_rows=target,ligand=qry,response=signal,potency=value.astype('f'),measured=available,
   weights=w.clip(.20,5.).astype('f'),direct_count=count.astype('i4'),index=tr.astype('i4'),risk=risk)
def spans(tab,centres):
 # All proteins, including short or unannotated ones, receive an ordered
 # stratified sample. Each local token reads 17 adjacent residues.
 length=tab['length'].astype('i4');offset=np.r_[0,length.cumsum()[:-1]].astype('i4')
 count=length.clip(max=GENERAL)
 j=np.arange(GENERAL,dtype='i4')
 uniform=np.floor((j[None]+.5)*length[:,None]/count[:,None]).astype('i4')
 uniform[j[None]>=count[:,None]]=-1
 locations=np.column_stack([uniform,centres])
 live=locations>=0
 # Rotate binding neighbourhoods separately within each same receptor.
 # The number of local witnesses for each entity is unchanged.
 rotate=locations.copy()
 tag=rotate[:,GENERAL:];tag[:]=np.where(tag<0,-1,(tag+np.maximum(length[:,None]//2,1))%length[:,None])
 assert np.array_equal(live,rotate>=0)
 scramble=np.arange(length.sum(),dtype='i4');rng=np.random.default_rng(SEED)
 for i,n in zip(offset,length):rng.shuffle(scramble[i:i+n])
 assert (locations<length[:,None]).all()and np.array_equal(np.sort(scramble),np.arange(length.sum()))
 return dict(length=length,offset=offset,centres=locations,rotated=rotate,permutation=scramble)
def prepare():
 tab=registry();flat,alphabet=corpus(tab);b=anchors(tab);a=assay(tab)
 d=spans(tab,b.pop('binding_centres'))
 stamp('verified',len(flat),len(a['response']),np.sum(a['measured']),np.sum(a['response']==-1),
    b['interface'].sum(),np.sum(a['risk'][np.unique(b['contact_rows'])]))
 return dict(**a,**b,**d,sequence=flat,alphabet=np.array(alphabet),axis=np.array(AXIS))
def check_material():
 label='sequence_history';p=ROOT/'registry.npz'
 if(J/(label+'.json')).is_file():
  info=verified(label);assert info['protocol']==sha(CONTRACT)and info['generator']==sha(Path(__file__));return
 source=prepare()
 if '--probe'in sys.argv:return
 assert not LOCAL and SCOPE=='publication'
 save(p,**source)
 done(label,[p],n_assay=len(source['ligand']),n_sites=len(source['entity']),input=USED,protocol=sha(CONTRACT),generator=sha(Path(__file__)))
if __name__=='__main__':check_material()
