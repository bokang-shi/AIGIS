"""Discover missing targets through concordance of three specialist rankings.

A candidate can be attested by ranking, utility and sign forecasts even where
the established retrieval does not supply it. Independent requires evidence
within a single query. Joint separately measures agreement among distinct
chemical owners in the same supplied library.
"""
from tail22 import *
from scipy.sparse import csr_matrix
def lists():
    r=roster()
    source=read(check(ARCHIVE/'orders.npz',INDEP))
    q=np.flatnonzero(r['safe']);eq(q,source['q']);eq(r['eligible'],source['eligible'])
    out={}
    names=dict(base='incoming',rank='earlier__raw_rank',gain='earlier__raw_utility',
        sign='earlier__raw_sign',first='earlier__late',new='related__late',
        sup='related__multiple',chem='related__raw',strict='related__strong',
        leader='related__leader',weak='sign__late',member='members__late')
    for name,key in names.items():
        v=source[key]
        checkorder(v,r['eligible'])
        fill=np.full((N,K),P,'i2')
        fill[q]=v
        out[name]=fill
    return out
def rankloc(menu,candidate):
    pos=np.where(menu[:,None]==candidate[:,:,None],np.arange(K,dtype='i2')+1,K+1)
    return pos.min(2)
def ballot(book,target):
    return {name:rankloc(v,target)for name,v in book.items()}
def aligned(book):
    target=book['gain']
    x=ballot(book,target)
    sign,rank,base=x['sign'],x['rank'],x['base']
    attested=(sign<=K)&(rank<=K)
    exposed=(x['new']<=K)|(x['first']<=K)
    selected=(x['sup']<=K)|(x['weak']<=K)|(x['member']<=K)
    # Each signal asks a different question about the personal nominations.
    obs=dict(signed=sign<=K,urgent=sign<=3,front=sign==1,
       all=attested,known=base<=K,admitted=exposed,four=attested&exposed,
       broad=attested&selected,strict=(x['strict']<=K)&attested,extra=x['chem']<=K,
       novelty=(sign<=K)&(base>K),new=(base>K)&attested,pure=(base>K)&exposed&attested)
    obs['importance']=(np.exp(.32*(1.-sign))*(sign<=K)).astype('f')
    obs['value']=np.power(np.maximum(1.,x['gain']*rank*sign),-.25).astype('f')*attested
    return target,x,{k:np.asarray(a,'f')for k,a in obs.items()}
def graph(n,edges):
    idx,weights=edges
    return csr_matrix((weights.ravel(),(np.repeat(np.arange(n),idx.shape[1]),idx.ravel())),shape=(n,n))
def speak(ids,values,lookup,network):
    n=len(ids)
    q=np.arange(len(ids))[:,None]
    a=csr_matrix((values.ravel(),(np.broadcast_to(q,ids.shape).ravel(),ids.ravel())),shape=(n,P+1))
    a.eliminate_zeros()
    g=network@a
    return np.asarray(g[np.broadcast_to(q,lookup.shape).ravel(),lookup.ravel()]).reshape(lookup.shape)
def pooling(ids,obs,edges):
    n=len(ids);g=graph(n,edges)
    return {name:speak(ids,x,ids,g)for name,x in obs.items()}
def point(utility,source,mask):
    best=np.where(mask,utility,-100.).argmax(1)
    j=np.arange(len(best))
    return NS(index=best,valid=mask[j,best],candidate=source[j,best],score=utility[j,best])
def diagnose(key='joint',family='gain'):
    h=Audit()
    book=lists()
    target,x,obs=aligned(book)
    ordinary=h.starts[key][:N]
    shown=rankloc(ordinary,target)
    for mode in (['local','nearest','uniform'] if key=='joint' else ['local']):
        if mode=='local':cons=obs
        else:
            idx,wt=bags()
            if mode=='uniform':wt=(wt>0).astype('f')/wt.shape[1]
            cons=pooling(target,obs,(idx,wt))
        listings=[]
        common=(target<P)&(shown>1)&(x['base']>2)
        for what,scores in cons.items():
            if what in ('known','extra'):continue
            eligible=(x['sign']<=10)&common
            if mode=='local':eligible&=x['sign']==1
            actor=point(scores+obs['value']*.000001,target,eligible)
            v=move(ordinary,actor.candidate,np.zeros(N,'i2'),actor.valid)
            stats=summary(h,key,ordinary,v)
            cuts=[.001,.25,.45,.60,.75,.90]if mode!='local'else [.001,.5]
            for cut in cuts:
                sel=actor.valid&(actor.score>=cut)
                if not np.any(sel):continue
                r=subset(stats,sel)
                listings.append(dict(label=what,cut=cut,stats=r))
        print(key,mode,'highest net AP',len(listings))
        for d in sorted(listings,key=lambda d:-d['stats'][1])[:5]:print(d['label'],d['cut'],*d['stats'])
        report(OUT/f'actors/consensus_{key}_{mode}.json',listings)
if __name__=='__main__':
    for key in ('ind','joint'):diagnose(key)
