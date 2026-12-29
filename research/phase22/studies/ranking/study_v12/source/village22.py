"""Community graph of the submitted chemistry for library prediction.

Construct weighted reciprocal nominee networks and Louvain partitions over
one canonical representative per molecular owner. No response, assay paper
or validation group accompanies any edge. Duplicate aliases retain the
same context as their canonical owner, and that owner may never vote.
"""
from vault import *
import networkx as nx
from scipy.sparse import csr_matrix
from series_decide22 import SOURCE
from types import SimpleNamespace as NS
VILLAGE=OUT/'village'
def compressed(i,x,n):
    return csr_matrix((x.ravel(),(np.broadcast_to(np.arange(n)[:,None],i.shape).ravel(),i.ravel())),shape=(n,n))
def design(d):
    which=d['rep'];n=len(which)
    assert np.unique(d['owner'][which]).size==n
    own={identifier:j for j,identifier in enumerate(d['owner'][which])}
    slots=np.array([own[v]for v in d['owner']],'i4')
    lookup=np.full(len(slots),-1,'i4');lookup[which]=np.arange(n)
    base=csr_matrix((n,n),dtype='f')
    components={}
    for name,floor,weight in [('hybrid',.17,.40),('pair',.34,.18),('atomic',.18,.18),('fragments',.12,.24)]:
        v=d[name+'_similarity'][which].astype('f')
        links=lookup[d[name][which]]
        assert (links>=0).all()and (links!=np.arange(n)[:,None]).all()
        peak=v[:,:1]
        affinity=(np.maximum(v-floor,0.)/(1.-floor))**1.75
        affinity*=np.exp((v-peak)/(.10+.10*peak))
        adjacency=compressed(links,affinity,n)
        # An unreciprocated edge remains available, but is discounted.
        union=adjacency.maximum(adjacency.T)
        mutual=adjacency.minimum(adjacency.T)
        use=(.25*union+.75*mutual).tocsr();use.eliminate_zeros()
        base=base+weight*use
    graph=nx.from_scipy_sparse_array(base)
    density=base.sum(1).A1
    count=np.diff(base.indptr)
    info={}
    tables={}
    for resolution in [.40,2.,10.,48.,144.]:
        clusters=nx.community.louvain_communities(graph,weight='weight',resolution=resolution,seed=90071,threshold=1.e-6)
        index=np.full(n,-1,'i4')
        for j,c in enumerate(clusters):index[list(c)]=j
        assert index.min()==0
        freq=np.bincount(index)
        tag='r'+str(int(resolution*100))
        info[tag]=dict(communities=len(freq),sizes=np.percentile(freq[index],[1,10,25,50,90,99,100]).tolist(),
            isolated=int((freq==1).sum()))
        tables[tag]=index[slots]
    return dict(slots=slots,representative=which,density=density[slots],degree=count[slots],q=d['q'],
            ptr=base.indptr,other=base.indices,weight=base.data,**tables),info
def main():
    directory=ARCHIVE/'series1';inputs=file(check(directory/'manifest.json',SOURCE))
    records={};outputs={}
    for k in range(4):
        tag=f'edges{k}.npz'
        data=read(check(directory/tag,inputs['edges'][tag]))
        tables,info=design(data)
        p=VILLAGE/f'communities{k}.npz';npz(p,**tables)
        records[tag]=info;outputs[p.name]=sha(p)
        log(k,[info[key]['sizes'][3]for key in info])
    report(VILLAGE/'map.json',dict(source=sha(Path(__file__)),networkx=nx.__version__,series=SOURCE,
             issued=outputs,diagnostic=records))
def packets():
    p=VILLAGE/'map.json';z=file(p);assert z['source']==sha(Path(__file__))
    grouping=roster()
    for k in range(4):
        file0=VILLAGE/f'communities{k}.npz'
        data=read(check(file0,z['issued'][file0.name]))
        eq(data['q'],np.flatnonzero(grouping['safe']&(grouping['fold']==k)))
        yield k,data
if __name__=='__main__':main()
