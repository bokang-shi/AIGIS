"""Read precisely one guarded historical role and two compact graph streams.

Storage order equals [dated C/P, original queries, W, B]. The explicit
training selector skips the query block. It has no test supervision, label
mask, score history, rank columns or assay outcomes for those molecules.
"""
from extended_labels22 import *
from extended_graph22 import GRAPHS
import fragment_data22 as fragment
import torch
BROAD_FP='8f5d06ca013af21d19dd449e20e0b6312dc8865469db5af20c92e1a8008a0924'
ROOT16=ROOT/'phase16_2026-12-20/core'
QUERIES=CP+np.arange(N)
def on_axis(locator):return locator+(locator>=CP).astype(locator.dtype)*N
def extensions():
    p=GRAPHS/'axis.json';m=file(p)
    assert m['matched']==sha(OUT/'ligand_graph/axis.json')
    assert m['source']==dict(encoder=sha(HERE/'ligand_graph22.py'),inputs=sha(HERE/'extended_identity22.py'),
         code=sha(HERE/'extended_graph22.py'),roles=PINS)
    assert m['count']==TOTAL
    return m,sha(p)
def graph(d,device):
    packs=[(fragment.GRAPH,d.evidence),(GRAPHS,d.extra)]
    n=CP+N+TOTAL
    assert d.evidence['count']==CP+N
    a,b=[int(sum(m['fields'][k]for _,m in packs))for k in ('atoms','edges')]
    z=NS(summary=np.empty((n,14),'f'),nodes=torch.empty((a,16),device=device,dtype=torch.uint8),
         bonds=torch.empty((b,4),device=device,dtype=torch.uint8),edges=torch.empty((b,2),device=device,dtype=torch.int32),
         erg=torch.empty((n,315),device=device,dtype=torch.float16))
    i=j=k=0
    for base,metadata in packs:
        first=i
        for name,digest in sorted(metadata['blocks'].items()):
            assert name==f'p{i-first:06}.npz'
            block=read(check(base/'blocks'/name,digest),'nodes','edges','links','erg','summary')
            count=block['summary'];r=len(count)
            c=len(block['nodes']);e=len(block['links'])
            assert c==count[:,0].sum()and e==count[:,1].sum()
            assert np.isfinite(block['erg']).all()and np.isfinite(count).all()
            assert np.all(block['edges'].max(1)<np.repeat(count[:,0],count[:,1].astype('i4')))
            z.summary[i:i+r]=count
            z.nodes[j:j+c].copy_(torch.from_numpy(block['nodes']))
            z.bonds[k:k+e].copy_(torch.from_numpy(block['links']))
            z.edges[k:k+e].copy_(torch.from_numpy(block['edges'].astype('i4')))
            z.erg[i:i+r].copy_(torch.from_numpy(block['erg']))
            i+=r;j+=c;k+=e
        assert i-first==metadata['count']
    assert (i,j,k)==(n,a,b)
    return z
def packed(d,device):
    a=torch.empty((CP+N+TOTAL,5,256),device=device,dtype=torch.uint8)
    p=np.load(check(ROOT16/'molecular/packed.npy',fragment.LIGAND),mmap_mode='r')
    w=np.load(check(ROOT16/'evidence/broadfp.npy',BROAD_FP),mmap_mode='r')
    x=read(check(EARLY/'direction/direction18.npz',fragment.PROFILE),'fp')['fp']
    assert len(p)==BASE and len(w)==743295 and len(x)==N
    c=d.address
    for reader,rows,start in [(p,c[:CP],0),(w,c[CP:CP+W]-BASE,CP+N),(p,c[CP+W:],CP+N+W)]:
        assert rows.min()>=0 and rows.max()<len(reader)
        for j in range(0,len(rows),8192):
            idx=rows[j:j+8192]
            a[start+j:start+j+len(idx)].copy_(torch.from_numpy(reader[idx]))
    a[CP:CP+N].copy_(torch.from_numpy(x))
    return a
def prepared():
    d=fragment.core();p=assemble()
    check0=file(EXPAND/'disjoint.json')
    assert check0['program']==sha(HERE/'extended_labels22.py')and check0['inputs']==PINS
    for k,x in vars(p).items():assert sig(x)==check0['fields'][k]
    r,keep=collapse()
    assert sig(keep)==check0['selected']and check0['mask']==r.receipt
    d.address=r.address
    eq(d.address[:CP],read(check(EARLY/'series/series_wide.npz',identities.WIDE),'broad_index')['broad_index'][d.rows[:CP]])
    assert len(p.i)==1913025 and len(p.source)==len(d.address)==CP+TOTAL
    eq(p.i[:len(d.ligands)],d.ligands);eq(p.t[:len(d.target)],d.target)
    eq(p.y[:len(d.sign)],d.sign)
    d.extra,d.extra_pin=extensions()
    d.claim=p;d.union=r
    d.mark=sha(EXPAND/'disjoint.json')
    return d
def role(d,scope,policy='all'):
    cut,rows=collapse(scope);eq(cut.address,d.address)
    doc=file(EXPAND/(scope+'.json'))
    assert doc['selected']==sig(rows)and doc['program']==sha(HERE/'extended_labels22.py')
    exclude=CP+np.asarray(d.extra['rejected'],'i8')
    rows=rows[~np.isin(rows,exclude)]
    x=d.claim
    if policy=='core':rows=rows[x.source[rows]==0]
    elif policy=='plus_w':rows=rows[x.source[rows]!=2]
    else:assert policy=='all'
    assert not cut.protected[rows].any()and not np.intersect1d(cut.component[rows],cut.query_component).size
    assert len(np.unique(cut.component[rows]))==len(rows)
    fit=on_axis(rows)
    assert not np.intersect1d(fit,QUERIES).size
    assert not (fit>=CP+N+TOTAL).any()
    usable=np.zeros(len(x.source),bool);usable[rows]=True
    active=usable[x.i]
    src=x.source[x.i]
    def counts(mask,wt=None):return np.bincount(x.t[mask],weights=wt,minlength=S).astype('f')
    all_counts=[];priors=[];sizes=[]
    for role_id in (0,1):
        matched=active&((src==0)if role_id==0 else(src!=0))&(x.y!=0)
        n=int(((x.source[rows]==0)if role_id==0 else(x.source[rows]!=0)).sum())
        total=counts(matched)
        plus=counts(matched&(x.y>0))
        if not n:
            n=sizes[0]['donors'];total,plus=all_counts[0]
        all_counts.append((total,plus))
        priors.extend([np.log((total+4)/(n-total+4)),np.log((plus+3)/(n-plus+4)),np.log((plus+2)/(total-plus+2))])
        sizes.append(dict(donors=int(((x.source[rows]==0)if role_id==0 else(x.source[rows]!=0)).sum()),
            active=int((matched&(x.y>0)).sum()),weak=int((matched&(x.y<0)).sum())))
    quantified=active&x.numeric;assert not (src[quantified]!=0).any()
    dose=counts(quantified,x.dose[quantified])/(counts(quantified)+8.)
    observed=counts(active&x.b)
    n=max(1,int((x.source[rows]==2).sum()))
    priors.append(dose)
    priors.append(np.log((observed+4)/(n-observed+4))if n>1 else np.full(S,-10.,'f'))
    prior=np.stack(priors,1).astype('f')
    assert prior.shape==(S,8)and np.isfinite(prior).all()
    return NS(fit=fit,probe=CP+d.q,counts=all_counts[0][0]+all_counts[1][0],prior=prior,
        receipt=dict(scope=scope,policy=policy,train=sig(fit),receiver=sig(CP+d.q),guard=cut.receipt,
          graphs=d.extra_pin,cp=d.inventory,assay=d.mark,density=sig(prior),n=len(fit),
          records=int(active.sum()),quantified=int(quantified.sum()),unsigned=int((active&(x.y==0)).sum()),
          sources=sizes,graph_omissions=len(exclude)))
class Repository(fragment.Material):
    def __init__(self,d,device='cuda',fingerprints=False):
        self.data=d;self.device=device
        x=d.claim
        put=lambda v:torch.as_tensor(v,device=device)
        self.outcome=put(np.column_stack([x.t,x.y,x.dose,x.numeric,x.endpoint,x.b]).astype('f'))
        self.source=put(np.r_[x.source[:CP],np.full(N,-1,'i1'),x.source[CP:]])
        self.profile={k:put(v)for k,v in fragment.feature_basis(d).items()}
        self.graph=graph(d,device)
        self.fp=packed(d,device)if fingerprints else None
        a,b=self.graph.summary[:,:2].astype('i8').T
        counts=np.bincount(on_axis(x.i),minlength=len(a))
        assert not counts[QUERIES].any()
        self.ptr=np.column_stack([a,b,counts])
        self.index=put(np.column_stack([self.ptr,fragment.cumulative(self.ptr)]).astype('i4'))
    def prepare(self,scope='disjoint',policy='all'):
        self.r=r=role(self.data,scope,policy)
        x=np.arcsinh(self.graph.summary)
        self.scale=(x[r.fit].mean(0),x[r.fit].std(0).clip(.02))
        self.descriptor=torch.as_tensor(((x-self.scale[0])/self.scale[1]).clip(-6.,6.),device=self.device)
        return r
    def block(self,ids,training):
        if training:assert not np.any((ids>=CP)&(ids<CP+N))
        else:assert np.all((ids>=CP)&(ids<CP+N))
        y=super().block(ids,training)
        y.domain=self.source.index_select(0,torch.as_tensor(ids,device=self.device))if training else None
        return y
if __name__=='__main__':
    inputs=prepared()
    for name in ('all','plus_w','core'):log(name,role(inputs,'disjoint',name).receipt)
