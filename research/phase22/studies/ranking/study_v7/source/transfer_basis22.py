"""Cross-scaffold chemical preference profiles for unknown-receptor transport.

Each source molecule contributes against its own measured alternatives.
A positive-only or weak-only record cannot generate an artificial contrast.
The receiving structures remain isolated from source ligands, source papers,
and exact receptor sequences throughout the held-receptor comparison.
"""
from surface22 import *
from exposure22 import episodes
from proof22 import dated
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
import argparse
RANGE=OUT/'cold_polarity'
LIGAND="43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c"
def ingredients():
    from proof22 import WIDE
    hist=dated()
    z=read(check(EARLY/'completion/episodes.npz',EPISODES),'donor','fold','train','representative','eligible','alias','scaffold')
    z['safe']=~episodes()['disjoint']
    p=check(ROOT/'phase16_2026-12-20/core/molecular/packed.npy',LIGAND)
    packed=np.load(p,mmap_mode='r')
    u=read(check(EARLY/'series/series_wide.npz',WIDE),'broad_index')
    compact=np.searchsorted(z['eligible'],hist.target)
    eq(z['eligible'][compact],hist.target)
    return NS(**z,x=hist,fp=packed,addr=u['broad_index'][hist.representative],compact=compact)
def roles(d,split,k):
    assert split in ('prot0','family1')and k in range(4)
    warm=OUT/'polarity'/f'f{k}';rule=file(warm/'no_id.json')
    study=read(check(warm/'registry.npz',rule['provenance']['protocol']['registry']))
    root=RANGE/split/f'f{k}'
    protocol=file(root/'all.json')['provenance']['protocol']
    assert protocol['fold']==k and protocol['excluded_overlap']==0
    assert protocol['design']['split']==split and protocol['design']['source']==EPISODES
    assert protocol['warm']==sha(warm/'no_id.json')
    reg=read(check(root/'registry.npz',protocol['registry']))
    withheld=reg['excluded']
    veto=withheld[d.compact]
    all_papers=np.unique(d.x.doc[veto])
    allow=~veto&~np.isin(d.x.doc,all_papers)
    assert sig(np.flatnonzero(allow))==protocol['design']['allowed_records']
    x=d.x
    mentor=allow&d.safe[x.i]&d.donor[k,x.i]
    active=mentor&(x.label>0)
    weak=mentor&(x.label<0)
    na=np.bincount(x.i[active],minlength=len(d.safe));nw=np.bincount(x.i[weak],minlength=len(d.safe))
    mixed=np.flatnonzero((na>0)&(nw>0))
    assert sig(mixed)==protocol['train']['identity']
    # The registered validation roles include selected dated assays only.
    # For this additional comparison omit every source paper linked even
    # to unassigned records of the receiving identities.
    receive=reg['molecules']
    assigned=np.isin(x.i,receive)
    extra_docs=np.unique(x.doc[assigned])
    original=mentor&np.isin(x.i,mixed)
    assert not np.intersect1d(x.doc[original],x.doc[assigned&d.train]).size
    reject=mentor&np.isin(x.doc,extra_docs)
    removed_papers=int(len(np.intersect1d(x.doc[original],extra_docs)))
    mentor&=~reject
    mixed=np.intersect1d(x.i[mentor&(x.label>0)],x.i[mentor&(x.label<0)])
    valid=mentor&np.isin(x.i,mixed)
    assert not withheld[d.compact[valid]].any() and not np.intersect1d(x.doc[valid],all_papers).size
    for names in (np.arange(len(d.safe)),d.alias,d.scaffold):
        assert not np.intersect1d(names[mixed],names[receive]).size
    assert not np.intersect1d(x.doc[valid],x.doc[np.isin(x.i,receive)]).size
    receiver=reg['warm_index'];index=study['local'][receiver]
    address=np.searchsorted(receive,study['molecule'][index]);eq(receive[address],study['molecule'][index])
    subjects=np.column_stack([study['positive_target'][receiver],study['weak_target'][receiver]])
    pair=np.searchsorted(d.eligible,subjects)
    eq(d.eligible[pair],subjects);eq(reg['target_mask'][pair],reg['held'])
    source=x.i[valid]
    row=np.searchsorted(mixed,source);column=d.compact[valid]
    act=x.label[valid]>0
    def sparse(flag):
        counts=np.bincount(row[flag],minlength=len(mixed))
        return csr_matrix((1./np.sqrt(counts[row[flag]]).astype('f'),(row[flag],column[flag])),shape=(len(mixed),S))
    pos,neg=sparse(act),sparse(~act)
    p=np.asarray(pos.sum(0)).ravel();n=np.asarray(neg.sum(0)).ravel()
    assert np.all((p+n)[withheld]==0)
    receipt=dict(held=sha(root/'all.json'),cross=protocol['registry'],queries=sig(receive),
        training=sig(np.flatnonzero(valid)),assigned=sig(pair),support=sig(p+n),
        additional_papers=removed_papers,removed_rows=int((original&~valid).sum()),records=int(valid.sum()))
    return NS(q=address,targets=pair,held=reg['held'],pos=pos,neg=neg,plus=p,minus=n,
       available=(p+n)>0,train=mixed,test=receive,inputs=receipt,withheld=withheld)
def descriptors(d,b,view):
    def x(ids):
        bits=np.unpackbits(d.fp[d.addr[ids],view],axis=1).astype('f')
        return bits/np.sqrt(bits.sum(1,keepdims=True).clip(min=1))
    return x(b.train),x(b.test)
def estimates(d,b,view,whiten):
    x,z=descriptors(d,b,view)
    scale=(b.plus+b.minus).clip(min=1.e-5)
    prior=(b.plus-b.minus)/(b.plus+b.minus+6.)
    # Dense dot products represent the mean of normalised per-view overlap
    # against known active and known weak ligands on each source target.
    xp=b.pos.T@x;xn=b.neg.T@x
    mean=x.mean(0)
    positive=z@xp.T;negative=z@xn.T
    global_sim=(z@mean)[:,None]
    advantage=(positive+3*global_sim)/(b.plus+3.)-(negative+3*global_sim)/(b.minus+3.)
    response=(positive-negative)/(positive+negative+6*global_sim+.01)
    nearest=(positive-negative-(positive+negative)*prior)/(global_sim+.01)/(scale[None]**.5)
    if not whiten:return np.stack([response,advantage,nearest],2)
    # Ridge whitening regularises recurrent scaffold bits. The solve has
    # one 2,048-dimensional factorisation, shared by all source receptors.
    residual=xp-xn-(xp+xn)*prior[:,None]
    residual-=(b.plus-b.minus-(b.plus+b.minus)*prior)[:,None]*mean
    x-=mean;z-=mean
    gram=x.T@x
    gram.flat[::len(gram)+1]+=8.
    factor=cho_factor(gram,overwrite_a=True,check_finite=False)
    projected=cho_solve(factor,residual.T,overwrite_b=True,check_finite=False)
    ridge=z@projected
    return np.stack([response,advantage,nearest,ridge],2)
def build(d,split,k,method='ridge'):
    p=RESULT/'chemical'/split/f'source{k}.npz'
    c=p.with_suffix('.json')
    b=roles(d,split,k)
    setting=dict(plan=method,role=k,validation=split,profile=b.inputs,program=sha(Path(__file__)),
        chemistry=LIGAND,episodes=EPISODES,filters=sha(OUT/'identity/eligibility.json'))
    if c.exists():
        r=file(c);assert r['setup']==setting
        check(p,r['output']);return
    total=0.;start=time.time()
    for j in range(5):
        z=estimates(d,b,j,method=='ridge')
        assert np.isfinite(z).all()
        if j==0:total=z
        else:total+=z
        del z;gc.collect()
        log('coefficient',split,k,j,len(b.train),len(b.test),round(time.time()-start,1))
    prior=(b.plus-b.minus)/(b.plus+b.minus+6.)
    y=total*.20
    assert not np.any(y[:,b.withheld])
    # No archive outcome vectors are exported. The orientation of each
    # historical test pair is applied by the separate evaluation reader.
    atomic(p,lambda f:np.savez(f,profiles=y.astype('f2'),prior=prior,support=b.plus+b.minus,
       withheld=b.withheld,molecules=b.test))
    report(c,dict(setup=setting,output=sha(p),seconds=round(time.time()-start,2),size=p.stat().st_size))
def main():
    d=ingredients()
    for k in range(4):
        for split in ('prot0','family1'):
            build(d,split,k)
            gc.collect()
if __name__=='__main__':main()
