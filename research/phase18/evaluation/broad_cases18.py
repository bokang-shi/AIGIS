"""Deterministic input-only examples for the live broad admission wrapper.

There are no assay, study, target-truth, or evaluation-metric reads. Cases
are drawn before comparing with any live trace. The source cohorts and
diagnostic strata stay outside the input file and deployment package.
"""
from pathlib import Path
import ast,csv,hashlib,json,io,os
import numpy as np
ROOT=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
T=ROOT/'evaluation'
H=Path(__file__).resolve().parent
PUBLIC=ROOT/'publication/results'
OUT=T/'broad'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
PANELS=('offaxis','supported_late')
SEED=261218411
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text('utf8'))
def read(p,*keys):
 with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in keys}
def save(p,**kw):
 q=p.with_name(p.name+'.part')
 with q.open('wb')as f:np.savez_compressed(f,**kw)
 os.replace(q,p)
def dump(p,data):
 q=p.with_name(p.name+'.part');q.write_text(json.dumps(data,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n');os.replace(q,p)
def policy():
 names={}
 for node in ast.parse((H.parent/'broad.py').read_text(encoding='utf8')).body:
  if isinstance(node,ast.Assign)and isinstance(node.targets[0],ast.Name)and node.targets[0].id in ('ALIGN','BASE'):
   names[node.targets[0].id]=tuple(ast.literal_eval(node.value))
 return names
def axis():
 a=read(ROOT/'registry/full/axis.npz','acc','axis_sha256')
 assert str(a['axis_sha256'])==AXIS==hashlib.sha256(('\n'.join(a['acc'])+'\n').encode()).hexdigest()
 return a['acc']
def support():
 p=PUBLIC/'spatial/historical.npz'
 assert sha(p)=='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
 return read(p,'known')['known']
def resolution(name):
 p=T/'alignment/common/screen'/name
 sig=load(p/'screen.json')
 assert sig['name']==name and sig['rows']=={'offaxis':2951,'supported_late':45100}[name]
 assert sha(p/'orders.npz')==sig['files']['orders.npz']
 src={**sig['proof']['offer'],**sig['assets']['files']}
 return p,sig,src
def signed(name,files,*keys):
 p=PUBLIC/name
 assert sha(p)==files[p.relative_to(ROOT).as_posix()]
 return read(p,'origin',*keys)
def choose(name,rng):
 path,sig,files=resolution(name)
 fields=('origin','minimal_first','minimal','empirical_first','shield','sign_priority','screen_explicit','explore','fixed','sure')
 a=read(path/'orders.npz',*fields);ix=a['origin']
 assert hashlib.sha256(np.ascontiguousarray(ix).tobytes()).hexdigest()==sig['origin']
 assert sha(T/'publication_guard18.npz')==GUARD
 veto=read(T/'publication_guard18.npz','conservative_'+name+'_query_keep')
 assert next(iter(veto.values()))[ix].all()
 base=signed('offer_orders/'+name+'/full_specific_rescue_2_paired.npz',files,'refine','sparing','confidence')
 np.testing.assert_array_equal(ix,base['origin'])
 b=a['sure'];e=a['minimal_first'];other=a['explore']
 known=support()
 # Each trace can exercise a different member of the same frozen deployment.
 groups=[('random',17,np.ones(len(ix),bool)),
    ('unchanged',5,(e==b).all(1)),
    ('role_change',5,known[e[:,0]]!=known[b[:,0]]),
    ('ordered_change',4,(known[e[:,0]]==known[b[:,0]])&(e[:,0]!=b[:,0])),
    ('prior_screen',4,(b!=other).any(1)),
    ('direct_sparing',4,(base['refine']!=base['sparing']).any(1)),
    ('empirical_disagreement',4,(a['empirical_first']!=a['minimal']).any(1)),
    ('retained_leader',5,(e[:,0]==b[:,0])&(e[:,1:]!=b[:,1:]).any(1))]
 used=np.zeros(len(ix),bool);rows=[]
 for tag,size,selection in groups:
  avail=np.flatnonzero(selection&~used)
  query=rng.choice(avail,min(size,len(avail)),replace=False)
  used[query]=True;rows.extend((int(i),tag)for i in query)
 for i in rng.choice(np.flatnonzero(~used),48-len(rows),replace=False):rows.append((int(i),'random_extra'))
 rows.extend(((rows[0][0],'repeat_random'),(rows[-1][0],'repeat_directed')))
 assert len(rows)==50 and len(set(i for i,_ in rows))==48
 text=read(T/(name+'.npz'),'smiles')['smiles']
 return [dict(panel=name,row=i,origin=int(ix[i]),smiles=str(text[ix[i]]),kind=tag)for i,tag in rows]
def cases():
 OUT.mkdir(parents=True,exist_ok=True)
 rng=np.random.default_rng(SEED);rows=[]
 for panel in PANELS:rows.extend(choose(panel,rng))
 rng.shuffle(rows)
 for i,r in enumerate(rows):r['query_id']=f'broad-{i+1:03d}'
 table=OUT/'test.tsv';roster=OUT/'cases.npz';p=OUT/'cases.json'
 # An explicitly unchanged roster makes reruns safe without silently
 # overwriting expected rows for an assessment that is already underway.
 data=io.StringIO()
 w=csv.writer(data,delimiter='\t',lineterminator='\n')
 w.writerow(['query_id','smiles'])
 for r in rows:
  assert r['smiles']and not any(c in r['smiles']for c in '\r\n\t')
  w.writerow([r['query_id'],r['smiles']])
 if table.exists():assert table.read_bytes()==data.getvalue().encode()
 if not table.exists():table.write_bytes(data.getvalue().encode())
 arr={k:np.asarray([r[k]for r in rows])for k in ('query_id','panel','row','origin','kind')}
 if roster.exists():
  for k,v in read(roster,*arr).items():np.testing.assert_array_equal(arr[k],v)
 else:save(roster,**arr)
 info=dict(seed=SEED,script=sha(__file__),panel={k:sha(resolution(k)[0]/'screen.json')for k in PANELS},
     guard=GUARD,axis=AXIS,ids=sha(roster),inputs=sha(table),rows=len(rows),distinct=len(set(r['smiles'] for r in rows)),
     groups={k:int((arr['kind']==k).sum())for k in np.unique(arr['kind']).tolist()})
 if not p.exists():dump(p,info)
 else:assert load(p)==info
 print(info)
if __name__=='__main__':cases()
