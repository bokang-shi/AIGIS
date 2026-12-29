"""Historical supervision only for chemical target classification.

The teacher is the distribution of targets reported for other ligand aliases
in the same paper and endpoint. No future paper attribute enters the inputs.
Only the historical signed observations give active-vs-weak labels. A broad
B association never contributes an observed sign or numeric response.
"""
from bench import *
from motif_features18 import H,MODEL,ROLE,MAPPING,MAP_SHA
from alias_projection18 import FILE,MOLECULES,PINS,NREF
from series_paths18 import digest,compressed
from scipy import sparse
import gc
TEACHER=MODEL/'historical_targets.npz'
TAG='motif_teacher'
def peer_targets(alias,source,target,n,m):
 # Equal weight per paper/endpoint, then per *other alias*, then per target.
 # Collapse repeated aliases within each episode before computing peers.
 code=source.astype('i8')*n+alias
 coord=np.unique(code*m+target)
 block,col=np.divmod(coord,m)
 rows,addr,count=np.unique(block,return_inverse=True,return_counts=True)
 addr=addr.ravel()
 source,lig=np.divmod(rows,n)
 _,ep,degree=np.unique(source,return_inverse=True,return_counts=True)
 ep=ep.ravel()
 left=degree[ep]>1
 w=left/np.maximum(1,degree[ep]-1)
 # all receptor probabilities on the self row are subtracted elementwise.
 self_claim=sparse.csr_matrix((1./count[addr],(addr,col)),shape=(len(rows),m))
 cross=sparse.csr_matrix((np.ones(len(rows)),(ep,np.arange(len(rows)))),shape=(len(degree),len(rows)))
 bag=sparse.csr_matrix((w,(lig,ep)),shape=(n,len(degree)))
 own=sparse.csr_matrix((w,(lig,np.arange(len(w)))),shape=(n,len(rows)))
 total=(bag@(cross@self_claim)-own@self_claim).tocsr()
 assert total.data.min(initial=0.)>-1.e-8
 total.data[total.data<1.e-9]=0.;total.eliminate_zeros();total.sort_indices()
 # After omission, each valid episode carries unit mass.
 z=np.bincount(lig,weights=left.astype('f'),minlength=n)
 np.testing.assert_allclose(total.sum(1).A1,z,atol=1.e-6)
 coverage=z>0
 total.data/=np.repeat(z,np.diff(total.indptr))
 np.testing.assert_allclose(total.sum(1).A1,coverage,atol=1.e-6)
 assert np.all(total.data>0.)
 details=dict(episodes=len(degree),multi_alias=int((degree>1).sum()),groups=len(rows),measured=len(col),
   peer_pairs=total.nnz,peer_ligands=int(coverage.sum()),max_peers=int(np.diff(total.indptr).max()))
 return dict(peer_ptr=total.indptr.astype('i4'),peer_index=total.indices.astype('i4'),peer_weight=total.data.astype('f')),details
def outcome(c,ids,substrate,sign,e,px,n):
 # C/P23 is primary if available. W is used only where C/P23 is absent.
 # Discordance within the primary source removes sign supervision, even
 # when weaker source evidence is available for that address.
 cp=(c&3)|((c>>2)&3);w=(c>>5)&3;b=(c&16)>0
 measured=(cp==1)|(cp==2);extra=(cp==0)&((w==1)|(w==2))
 sign_weight=measured.astype('f')+.72*extra.astype('f')
 active=(cp==2)|(extra&(w==2))
 support=np.where(active,sign_weight,np.where(b&(cp==0)&(w==0),.38,0.)).astype('f')
 assert np.array_equal((sign_weight>0),measured|extra)
 assert np.all((c[ids]&(1<<(e*2+sign)))>0)
 # Conditional and absolute scales have separate outputs. Quantitative
 # labels require a finite exact value, a consistent sign and compatible
 # recorded direction at the conventional 1 micromolar threshold.
 numeric=np.isfinite(px)&measured[ids]&((px>=6)==sign)
 margin=np.tanh((px[numeric]-6.)/1.4)
 m=np.bincount(ids[numeric],minlength=len(c))
 grade=np.bincount(ids[numeric],weights=margin,minlength=len(c))/np.maximum(m,1)
 # Within-ligand, same paper and endpoint centred signed residual.
 _,ix,count=np.unique(substrate,return_inverse=True,return_counts=True);ix=ix.ravel()
 avg=np.bincount(ix,weights=sign)/count
 resid=sign-avg[ix]
 inc=measured[ids]&(count[ix]>1)
 p=np.bincount(ids[inc],minlength=len(c))
 select=np.bincount(ids[inc],weights=resid[inc],minlength=len(c))/np.maximum(p,1)
 assert np.all(np.sign(grade[m>0])*(2.*active[m>0]-1.)>=0.)
 assert np.all(np.sign(select[p>0])*(2.*active[p>0]-1.)>=0.)
 freq=np.where(measured,1.,np.where(extra,.72,np.where(b,.56,.62)))
 def norm(v):
  return v/np.maximum(1.e-9,np.repeat(np.bincount(n,weights=v,minlength=H),np.bincount(n,minlength=H)))
 use=sign_weight>0
 q=np.column_stack((norm(freq),norm(support),active,norm(sign_weight),grade,norm(m>0),select,norm(p>0))).astype('f')
 assert np.isfinite(q).all()and np.max(np.abs(q))<=1.001
 notes=dict(cells=len(c),primary=int(measured.sum()),secondary=int(extra.sum()),reported_active=int(active.sum()),
  broad_only=int(((support>0)&~active).sum()),numeric=int((m>0).sum()),measured_weaks=int((use&~active).sum()),
  matched_panels=int((p>0).sum()),selective=int(np.count_nonzero(select)))
 return q,notes
def source():
 assert sha(MAPPING)==MAP_SHA and sha(FILE)==PINS[FILE.name] and sha(MOLECULES)==PINS[MOLECULES.name]
 d=read(MAPPING,'index','lig','t','value')
 x=read(FILE,'eligible','lig','t','case')
 for k,j in (('lig','lig'),('t','t'),('case','value')):np.testing.assert_array_equal(x[k],d[j])
 own=d['index'];assert len(own)==NREF and np.array_equal(np.unique(own),np.arange(H))
 receptor=np.flatnonzero(x['eligible']).astype('i4')
 assert len(receptor)==2117
 n=d['lig'];t=d['t'];c=d['value'];coord=n.astype('i8')*TGT+t
 assert len(n)==2300601 and np.all(coord[1:]>coord[:-1])
 ptr=np.r_[0,np.cumsum(np.bincount(n,minlength=H))].astype('i4')
 col=np.searchsorted(receptor,t).astype('i4');np.testing.assert_array_equal(receptor[col],t)
 study=read(MOLECULES,*['assay_'+k for k in ('lig','doc','e','y','px','t')])
 keep=x['eligible'][study['assay_t']]
 lig,doc,e,y,px,tr=[study['assay_'+k][keep]for k in ('lig','doc','e','y','px','t')]
 assert len(lig)==841466 and doc.max()<30000 and doc.min()>=0 and np.isin(e,[0,1]).all()
 assay=doc*2+e;panel=lig.astype('i8')*60000+assay
 a=own[lig];addr=a.astype('i8')*TGT+tr
 ids=np.searchsorted(coord,addr);assert np.array_equal(coord[ids],addr)
 labels,notes=outcome(c,ids,panel,y,e,px,n)
 peers,stats=peer_targets(a,assay,col[ids],H,len(receptor))
 labels=dict(ptr=ptr,index=col,value=labels,receptor=receptor,**peers)
 assert labels['value'].shape==(2300601,8)
 return labels,dict(rows=notes,context=stats,supervised_ligands=int((np.diff(ptr)>0).sum()))
def main(test=False):
 t=time.time();labels,notes=source()
 log('agreement, leave-one-alias-out, availability',notes,round(time.time()-t,1))
 if test:return
 assert ON_CX3
 compressed(TEACHER,**labels)
 done(TAG,[TEACHER],role=ROLE,source=sha(Path(__file__)),sha_input=[MAP_SHA,PINS[FILE.name],PINS[MOLECULES.name]],
    counts=notes,seconds=time.time()-t)
def verified_labels():
 f=REPORT/(TAG+'.json');r=json.loads(f.read_text())
 assert r['role']==ROLE and r['source']==sha(Path(__file__)) and r['files'][TEACHER.name]==sha(TEACHER)
 return read(TEACHER),sha(f)
def fixture():
 a=np.asarray([1,1,1,1,1,2,2,3,4,4]);s=np.array([1,1,1,1,2,1,1,1,2,3]);t=np.asarray([1,2,2,2,3,0,1,2,0,3])
 x,m=peer_targets(a,s,t,5,4);full=sparse.csr_matrix((x['peer_weight'],x['peer_index'],x['peer_ptr']),shape=(5,4)).toarray()
 for i,ref in enumerate(full):
  rows=[]
  for doc in np.unique(s[a==i]):
   other=[]
   for j in np.unique(a[(s==doc)&(a!=i)]):
    freq=np.bincount(np.unique(t[(s==doc)&(a==j)]),minlength=4);other.append(freq/freq.sum())
   if other:rows.append(np.mean(other,0))
  np.testing.assert_allclose(ref,np.mean(rows,0)if rows else np.zeros(4),atol=1.e-6)
 print('verified equal-weight LOO, repeated identity, duplicate target and singletons')
if __name__=='__main__':
 fixture()
 if '--fixture'not in sys.argv:main('--test'in sys.argv)
