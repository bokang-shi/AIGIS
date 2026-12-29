"""Packed ragged graph material and historical expression of assay outcomes.

Each historical ligand has one two-dimensional graph, a variable collection
of measured interactions, and a role-independent protein bank. Only the
historical observations behind the signed-slate experiment enter training.
The 18,323 queries have distinct row addresses solely for returning forecasts.
"""
from vault import *
from exposure22 import episodes
from proof22 import dated,PROFILE,WIDE
from surface22 import registry,load
from types import SimpleNamespace as NS
import torch,math
GRAPH=OUT/'ligand_graph'
FUSION='0531df6c63cc4b201ceb1abff6351a11c73b0082f263eee55cd689105fff0505'
LIGAND='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
def cumulative(count):
    return count.cumsum(0)-count
def core():
    evidence=file(GRAPH/'axis.json')
    assert evidence['source']==sha(HERE/'ligand_graph22.py')
    assert evidence['screen']==sha(OUT/'identity/eligibility.json')
    x=read(check(GRAPH/'axis.npz',evidence['packet']))
    ep=read(check(EARLY/'completion/episodes.npz',EPISODES),'eligible','representative','t','scaffold','donor','fold')
    seen=~episodes()['disjoint'];n=int(seen.sum())
    eq(x['members'],np.flatnonzero(seen))
    eq(x['rows'][:n],ep['representative'][seen]);eq(x['rows'][n:],481044+np.arange(N))
    record=dated()
    use=seen[record.i]
    address=(np.cumsum(seen)-1)[record.i[use]]
    eq(np.unique(address),np.arange(n))
    target=ep['t'][use].astype('i4')
    y=record.label[use].astype('i1')
    eq(ep['eligible'][target],record.target[use])
    assert record.year[use].max()<=2023 and len(y)==690658 and n==440770
    assert (np.diff(address*S+target)>0).all()
    px=record.px[use].copy();endpoint=record.e[use].astype('i1')
    potency=np.nan_to_num((px-6.35)/1.35,nan=0.).clip(-3,3)
    raw=read(check(OUT/'calibrations/roster.npz',FUSION),'q','eligible','ids')
    eq(raw['eligible'],ep['eligible']);eq(raw['q'],np.flatnonzero(roster()['safe']))
    nominees=raw['ids']
    compact=np.where(nominees>=0,np.searchsorted(raw['eligible'],nominees),S)
    return NS(n=n,evidence=evidence,history=seen,ligands=address,target=target,sign=y,
              potency=potency.astype('f'),quantified=np.isfinite(px),endpoint=endpoint,
              paper=record.doc[use],year=record.year[use],eligible=ep['eligible'],q=raw['q'],nominees=compact,
              fold=ep['fold'][seen],donor=ep['donor'][:,seen],scaffold=ep['scaffold'][seen],
              rows=x['rows'],inventory=sha(GRAPH/'axis.json'))
def feature_basis(d):
    r=registry();eq(d.eligible,r.id)
    full=load(r,'esm')[:,2]
    domain=load(r,'esm_domain')[:,2]
    def norm(x,valid):
        a=x[valid]
        x=(x-a.mean(0))/a.std(0).clip(.001)
        x[~valid]=0.
        return x.clip(-5.,5.).astype('f')
    def site(key):
        a=load(r,key);valid=r.slots
        residual=(a-full[:,None])*valid[:,:,None]
        avg=residual.sum(1)/valid.sum(1,keepdims=True).clip(1)
        return norm(avg,valid.any(1))
    z=read(check(EARLY/'direction/direction18.npz',PROFILE),'protein','eligible')
    eq(np.flatnonzero(z['eligible']),r.id)
    return dict(metadata=norm(z['protein'][r.id].astype('f'),np.ones(S,bool)),
           sequence=norm(full,r.covered),domain=norm(domain-full,r.domain),
           regional=site('esm_cavity'),control=site('esm_cavity_control'))
def role(d,omit=None):
    if omit is None:
        fit=np.arange(d.n)
        test=d.n+d.q
    else:
        fit=np.flatnonzero(d.donor[omit])
        test=np.flatnonzero(d.fold==omit)
        for x in (d.scaffold,np.arange(d.n)):
            assert not np.intersect1d(x[fit],x[test]).size
        assert not np.intersect1d(d.paper[np.isin(d.ligands,fit)],d.paper[np.isin(d.ligands,test)]).size
    accepted=np.isin(d.ligands,fit)
    a=d.sign[accepted]>0;t=d.target[accepted];stim=d.potency[accepted];admissible=d.quantified[accepted]
    n=np.bincount(t,minlength=S).astype('f')
    plus=np.bincount(t[a],minlength=S).astype('f')
    label_count=np.bincount(t[admissible],minlength=S)
    exposure=np.bincount(t[admissible],weights=stim[admissible],minlength=S)
    level=exposure/(label_count+8.)
    logits=np.stack([np.log((n+4.)/(len(fit)-n+4.)),np.log((plus+3.)/(len(fit)-plus+4.)),
             np.log((plus+2.)/(n-plus+2.)),level],1).astype('f')
    return NS(fit=fit,test=test,prior=logits,count=n,active=plus,split=omit,
              receipt=dict(training=sig(fit),evaluation=sig(test),row_count=int(accepted.sum()),
                           active=int(a.sum()),quantified=int(admissible.sum()),prior=sig(logits)))
def stream_graphs(d,device):
    meta=d.evidence
    total=d.n+N;atoms=int(meta['fields']['atoms']);links=int(meta['fields']['edges'])
    def create(n,w,dtype):return torch.empty((n,w),dtype=dtype,device=device)
    nodes=create(atoms,16,torch.uint8)
    edges=create(links,2,torch.int32)
    bonds=create(links,4,torch.uint8)
    erg=create(total,315,torch.float16)
    summary=np.empty((total,14),'f');row=node=edge=0
    for name,digest in sorted(meta['blocks'].items()):
        assert name==f'p{row:06}.npz'
        block=read(check(GRAPH/'blocks'/name,digest),'nodes','edges','links','erg','summary')
        heights=block['summary'];num=len(heights);a=len(block['nodes']);b=len(block['links'])
        assert a==heights[:,0].sum()and b==heights[:,1].sum()
        assert np.all(block['edges'].max(1)<np.repeat(heights[:,0],heights[:,1].astype('i4')))
        assert np.isfinite(block['erg']).all()
        for key,array,pos in [('nodes',nodes,node),('edges',edges,edge),('links',bonds,edge),('erg',erg,row)]:
            v=block[key]
            if key=='edges':v=v.astype('i4')
            array[pos:pos+len(v)].copy_(torch.from_numpy(v))
        summary[row:row+num]=heights
        row+=num;node+=a;edge+=b
    assert (row,node,edge)==(total,atoms,links)
    return NS(summary=summary,nodes=nodes,edges=edges,bonds=bonds,erg=erg)
def chemistry(d,device):
    library=read(check(EARLY/'series/series_wide.npz',WIDE),'broad_index')['broad_index']
    cursor=library[d.rows[:d.n]]
    app=read(check(EARLY/'direction/direction18.npz',PROFILE),'fp')['fp']
    archive=np.load(check(ROOT/'phase16_2026-12-20/core/molecular/packed.npy',LIGAND),mmap_mode='r')
    packed=torch.empty((d.n+N,5,256),dtype=torch.uint8,device=device)
    for j in range(0,d.n,8192):
        p=cursor[j:j+8192]
        packed[j:j+len(p)].copy_(torch.from_numpy(archive[p]))
    assert app.shape==(N,5,256)
    packed[d.n:].copy_(torch.from_numpy(app))
    return packed
class Material:
    def __init__(self,data,device='cuda',include_fp=True):
        self.data=d=data;self.device=device
        def put(x):return torch.as_tensor(x,device=device)
        self.outcome=put(np.column_stack([d.target,d.sign,d.potency,d.quantified,d.endpoint]).astype('f'))
        self.profile={k:put(a)for k,a in feature_basis(d).items()}
        self.fp=chemistry(d,device)if include_fp else None
        self.graph=stream_graphs(d,device)
        n,m=self.graph.summary[:,:2].astype('i8').T
        count=np.bincount(d.ligands,minlength=len(n))
        self.ptr=np.stack([n,m,count],axis=1)
        self.index=put(np.column_stack([self.ptr,cumulative(self.ptr)]).astype('i4'))
        self.scale=None
    def prepare(self,fold=None):
        self.r=r=role(self.data,fold)
        x=self.graph.summary
        x=np.arcsinh(x)
        self.scale=(x[r.fit].mean(0),x[r.fit].std(0).clip(.02))
        aux=((x-self.scale[0])/self.scale[1]).clip(-6.,6.)
        self.descriptor=torch.as_tensor(aux,dtype=torch.float32,device=self.device)
        return r
    def block(self,ids,training):
        sizes=self.ptr[ids].sum(0)
        x=torch.as_tensor(ids,device=self.device)
        n=len(ids)
        z=self.index.index_select(0,x)
        # The CPU already knows all three ragged sizes. Supplying output_size
        # avoids one device synchronization for every packed segment.
        def address(first,counts,prior):
            total=int(sizes[first])
            group=torch.repeat_interleave(counts,output_size=total).long()
            step=torch.arange(total,device=self.device)
            local=step-prior.index_select(0,group)
            at=local+z[:,first+3].index_select(0,group)
            return group,at
        start=z[:,:3].long().cumsum(0)-z[:,:3]
        node,na=address(0,z[:,0],start[:,0])
        owner,ea=address(1,z[:,1],start[:,1])
        edges=self.graph.edges.index_select(0,ea)+start[:,0].index_select(0,owner)[:,None]
        ask=None
        if training:
            group,where=address(2,z[:,2],start[:,2])
            ask=(group,self.outcome.index_select(0,where))
        return NS(count=n,nodes=self.graph.nodes.index_select(0,na),bonds=self.graph.bonds.index_select(0,ea),
             edge=edges,location=node,erg=self.graph.erg.index_select(0,x),metadata=self.descriptor.index_select(0,x),
             fp=self.fp.index_select(0,x)if self.fp is not None else None,sizes=z[:,0],ask=ask)
def chunked(rows,bound,generator=None):
    if generator is not None:rows=generator.permutation(rows)
    for j in range(0,len(rows),bound):
        yield rows[j:j+bound]
if __name__=='__main__':
    x=core();y=role(x)
    log('graph data',x.inventory,y.receipt)
