"""Isolated numerical subset built by skeleton_isolate19.py. No training or query sources."""
import numpy as np
import ctypes as ct
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as gen
S=2117
WIDTH=32
SIGNS=('typed','anonymous','exclude_typed','exclude_anonymous')
GEN=gen.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
TABLE=np.unpackbits(np.arange(256,dtype='u1')[:,None],1).sum(1).astype('u1')

def pointers(items,types):
    assert len(items)==len(types.split())
    for x,kind in zip(items,types.split()):
        assert x.flags.c_contiguous and x.dtype==np.dtype(kind),(x.shape,x.dtype,kind)
    return [ct.c_void_p(x.ctypes.data)for x in items]

def atom_code(a):
    z=a.GetAtomicNum()
    c=a.GetFormalCharge()
    if not 2<=z<=118 or not -15<=c<=15:raise ValueError('unknown heavy atom or unsupported formal charge')
    return 1+(z*32+c+15)*2+int(a.GetIsAromatic())

def bond_code(b):
    # RDKit bond type integer. No stereo labels or query-dependent pruning.
    return int(b.GetBondType())+1

def canonical(ids,inside,labels):
    """Encode the two vertex-coloured ring-system graphs with synthetic atom colours.
    All singleton atoms share one texture-hidden code. Only element, charge and
    aromatic state are encoded on typed vertices. Bond types are represented by
    subdivision vertices so sanitization, valence and external substitution do
    not alter the canonical strings. Both controls ignore stereochemistry.
    """
    if len(ids)==1:return 'v','v'+str(labels[ids[0]])
    lookup={i:j for j,i in enumerate(ids)}
    def form(real):
        m=Chem.RWMol()
        def add(value):
            a=Chem.Atom(6);a.SetNoImplicit(True);a.SetIsotope(value)
            return m.AddAtom(a)
        for i in ids:add(labels[i] if real else 1)
        for i,j,b in inside:
            k=add(12000+(b if real else 1))
            m.AddBond(lookup[i],k,Chem.BondType.SINGLE);m.AddBond(lookup[j],k,Chem.BondType.SINGLE)
        m.UpdatePropertyCache(strict=False)
        return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
    return form(False),form(True)

def structure(m):
    if m is None:raise ValueError('registered parse failure')
    if m.GetNumHeavyAtoms()!=m.GetNumAtoms():m=Chem.RemoveAllHs(m,sanitize=False);Chem.GetSymmSSSR(m)
    n=m.GetNumAtoms()
    if n==0 or n>=32768:raise ValueError('unsupported atom count')
    labels=[atom_code(a)for a in m.GetAtoms()]
    adj=[[]for i in range(n)];ring=[];links=[]
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if b.IsInRing():
            adj[i].append(j);adj[j].append(i);ring.append((i,j,bond_code(b)))
        else:links.append((i,j,bond_code(b)))
    cluster=[-1]*n;groups=[]
    for i in range(n):
        if cluster[i]!=-1:continue
        c=len(groups);cluster[i]=c;todo=[i];groups.append(todo)
        for a in todo:
            for v in adj[a]:
                if cluster[v]<0:cluster[v]=c;todo.append(v)
    k=len(groups);internal=[[]for _ in groups]
    for i,j,b in ring:
        assert cluster[i]==cluster[j];internal[cluster[i]].append((i,j,b))
    arc=[[]for _ in groups]
    for i,j,b in links:
        a,c=cluster[i],cluster[j];assert a!=c
        arc[a].append((c,i,b));arc[c].append((a,j,b))
    assert len(links)==k-len(Chem.GetMolFrags(m))
    inverse={};tokens=[];nodes=[];edge=[];port=[]
    for a,ids in enumerate(groups):
        neutral,typed=canonical(ids,internal[a],labels)
        tokens.append((neutral,typed))
        row=arc[a]
        nodes.append((len(ids),0,0,len(edge),len(row),len(port)))
        for dest,u,bond in row:
            assert (a,dest)not in inverse
            inverse[a,dest]=len(edge)
            edge.append([dest,-1,bond,labels[u]])
        if len(ids)==1 or len(row)<2:port.extend([0]*(len(row)**2))
        else:
            for _,u,_ in row:
                frontier=[u];dist={u:0}
                for h in frontier:
                    for v in adj[h]:
                        if v not in dist:dist[v]=dist[h]+1;frontier.append(v)
                port.extend(dist[v]for _,v,_ in row)
    for (a,c),j in inverse.items():edge[j][1]=inverse[c,a]
    assert sum(len(g)for g in groups)==n==m.GetNumHeavyAtoms()
    return (tokens,nodes,edge,port)

FINGERPRINTS=(gen.GetMorganGenerator(radius=3,fpSize=2048,includeChirality=False),
     gen.GetRDKitFPGenerator(maxPath=6,useHs=False,fpSize=2048,branchedPaths=True),
     gen.GetAtomPairGenerator(maxDistance=20,includeChirality=False,fpSize=2048,countSimulation=True))

def anonymous(m):
    # This object represents graph incidence only. Do not add implicit H,
    # aromaticity, charge, stereochemical labels, maps, isotope, or coordinates.
    z=Chem.RWMol()
    for _ in range(m.GetNumAtoms()):
        a=Chem.Atom(6);a.SetNoImplicit(True);z.AddAtom(a)
    for b in m.GetBonds():
        z.AddBond(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),Chem.BondType.SINGLE)
    z.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(z)
    return z

def vector(m):
    g=anonymous(m)
    code=Chem.MolToSmiles(g,isomericSmiles=False,canonical=True)
    fp=np.stack([np.packbits(f.GetFingerprintAsNumPy(obj),bitorder='little')
        for obj in (m,g)for f in FINGERPRINTS])
    return fp.reshape(2,3,256),code

def parse(rows):
    # Assignment of exact anonymous identity is over full canonical strings.
    # No hashed fingerprint or digest equality decides an exact identity.
    terms=[];codes=[];dims=[];ports=[];arcs=[];nodes=[];vocab={}
    with rdBase.BlockLogs():
        for line,expected in rows:
            raw=Chem.MolFromSmiles(line)
            if raw is None:raise ValueError('structure unavailable')
            key=np.packbits(GEN.GetFingerprintAsNumPy(raw),bitorder='little')
            if key.tobytes()!=expected:raise ValueError('primary molecular identity failed')
            m=raw
            if m.GetNumHeavyAtoms()!=m.GetNumAtoms():
                m=Chem.RemoveAllHs(raw,sanitize=False);m.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(m)
            words,features,edges,port=structure(m)
            fp,code=vector(m);terms.append(fp);codes.append(code)
            dims.append((len(features),len(edges),len(port)))
            for (neutral,chemical),r in zip(words,features):
                a=vocab.setdefault(neutral,len(vocab));b=vocab.setdefault(chemical,len(vocab))
                nodes.append((r[0],a,b,*r[3:]))
            ports.extend(port);arcs.extend(edges)
    forest=(list(vocab),np.asarray(nodes,'i4').reshape(-1,6),np.asarray(arcs,'i4').reshape(-1,4),
        np.asarray(ports,'i2'),np.asarray(dims,'i4').reshape(-1,3),{})
    return forest,np.stack(terms),codes

def pop(v):
    z=np.empty(v.shape[:3],'i2')
    for i in range(0,len(v),3072):z[i:i+3072]=TABLE[v[i:i+3072]].sum(3,dtype='i2')
    return z

def process(fn,x,f,counts,thread,t=S,depth=WIDTH):
    n=len(x['bank']);q=len(x['query']);m=len(x['target'])
    assert f['channels'].shape==(n+q,2,3,256)and f['shape_id'].shape==(n+q,)
    assert counts.shape==(n+q,2,3)and np.min(counts[:,:,0])>0
    assert x['ptr'].shape==(t*2+1,)and len(x['who'])==len(x['alias'])==x['ptr'][-1]
    assert x['start'].shape==(q+1,)and m==x['start'][-1]
    assert np.all(np.diff(x['start'])>0) and np.all(np.diff(x['ptr'])>=0)and x['alias'].min()>=0
    assert x['target'].min()>=0 and x['target'].max()<t and f['channels'].ctypes.data%8==0
    donor=np.empty((m,4,2,2),'i4');value=np.empty_like(donor,dtype='u2')
    exact=np.empty((m,2),'i2');top=np.empty((q,4,depth),'i2');scores=np.empty((*top.shape,2,2),'u2')
    args=[f['channels'],counts,f['shape_id']]+[x[k]for k in ('ptr','who','alias','start','target')]
    args.extend([donor,value,exact,top,scores])
    res=fn(n,q,t,depth,thread,*pointers(args,'u1 i2 i4 i4 i4 i4 i4 i2 i4 u2 i2 i2 u2'))
    assert res==0,res
    assert donor.min()>=-1 and donor.max()<n and not value[donor<0].any()and np.all(value[:,:,:,0]>=value[:,:,:,1])
    assert not ((donor[:,:,:,0]<0)&(donor[:,:,:,1]>=0)).any()
    assert top.min()>=0 and top.max()<t and np.all(np.diff(np.sort(top,2),axis=2)>0)
    assert exact.min()>=0 and exact.max()<32767
    identities=np.full(n,-1,'i4');identities[x['who']]=x['alias']
    np.testing.assert_array_equal(identities[x['who']],x['alias'])
    assert identities.min()>=0
    anonymous=f['shape_id'][q:]
    rows=np.repeat(np.arange(q),np.diff(x['start']));origin=f['shape_id'][rows]
    for j in range(4):
        best,other=donor[:,j,:,0],donor[:,j,:,1]
        alternate=other>=0
        assert np.all(anonymous[best[alternate]]!=anonymous[other[alternate]])
        assert np.all(identities[best[alternate]]!=identities[other[alternate]])
        if j>=2:
            assert not ((anonymous[donor[:,j]]==origin[:,None,None])&(donor[:,j]>=0)).any()
        if j==1:
            assert not ((exact>0)&(value[:,j,:,0]!=65535)).any()
    no_exact=exact==0
    for j in (0,1):np.testing.assert_array_equal(donor[:,j][no_exact],donor[:,j+2][no_exact])
    return dict(donor=donor,affinity=value,exact=exact,top=top,scores=scores)

MATCHES=['bag_neutral','bag_typed','loose_neutral','loose_typed','ports_neutral','ports_typed']

def align(f,g,pairs,threads):
    n=len(g['mass']);m=len(pairs)
    answer=np.empty((m,len(MATCHES)),dtype='i2')
    assert pairs.shape==(m,2) and m>0 and 0<=pairs.min()<=pairs.max()<n
    assert g['starts'].shape==(n+1,3) and (g['starts'][0]==0).all()and np.min(np.diff(g['starts'],axis=0))>=0
    assert g['starts'][-1].tolist()==[len(g[k])for k in ('nodes','edges','port')]
    args=[g[k]for k in ('starts','nodes','edges','port')]+[pairs,answer]
    ret=f(n,m,threads,*pointers(args,'i4 i4 i4 i2 i4 i2'))
    assert ret==0,ret
    assert answer.min()>=0 and np.all(answer[:,0]<=g['mass'][pairs].min(1))
    for i,j in ((0,1),(0,2),(1,3),(2,3),(2,4),(3,5),(4,5)):
        assert np.all(answer[:,i]>=answer[:,j]),(i,j)
    return answer

def descriptors(sim,raw,col):
    """Input [m, 2 signs, 2 distinct supports], [m,2,2,8]."""
    assert raw.shape[1:]==(2,2,8) and sim.shape==raw.shape[:3]
    # For absent support the stored integer fields are exactly zero.
    ligand,source=raw[:,:,:,0],raw[:,:,:,1]
    bag,loose,port=[raw[:,:,:,v+col]for v in (2,4,6)]
    assert np.all(port<=loose) and np.all(port<=np.minimum(ligand,source))
    q=port/np.maximum(ligand,1.)
    hit=port/np.maximum(source,1.)
    union=np.maximum(ligand+source,1.)
    j=port/np.maximum(union-port,1.)
    block=(sim,np.square(sim),q,hit,j,np.sqrt(sim*j),np.maximum(j-.5,0.),
           2.*(bag-loose)/union,2.*(loose-port)/union)
    v=np.stack(block,-1)
    # Retain evidence for unopposed weak and active measurements separately.
    # Equivalent summary dimensions for both incidence and chemical search.
    peak=v.max(2)
    margin=peak[:,0]-peak[:,1]
    return np.column_stack((v.reshape(len(v),-1),margin,np.maximum(margin,0.),
                           np.minimum(peak[:,0],peak[:,1]))).astype('f',copy=False)

class Fields:
    def __init__(self,ordinary,counts,sim,index,pairs):
        self.ordinary=ordinary
        self.counts=counts
        self.sim=sim
        self.index=index
        self.pairs=pairs
    def sub(self,idx):
        return Fields(self.ordinary[idx],self.counts[idx],self.sim[idx],self.index[idx],self.pairs)
    def get(self,name,increment=None):
        n=len(self.ordinary)
        if name=='ordinary':
            z=self.ordinary.reshape(n,4).astype('f')/65535.
            return np.column_stack((z,z*z,np.maximum(z-.55,0.)))
        if name=='identity':
            z=np.log1p(self.counts.astype('f'))
            return np.column_stack((z,z>0,(z[:,0]-z[:,1]),np.minimum(z[:,0],z[:,1]))).astype('f')
        if name in SIGNS:
            arm=SIGNS.index(name);col=int(arm in (0,2))
        elif name=='typed_anonymous':
            arm=0;col=0
        elif name=='anonymous_typed':
            arm=1;col=1
        else:raise ValueError(name)
        out=np.empty((n,63),'f')
        for j in range(0,n,16384):
            rows=slice(j,j+16384)
            raw=self.pairs[self.index[rows,arm]].astype('f')
            value=self.sim[rows,arm].astype('f')/65535.
            out[rows]=descriptors(value,raw,col)
        assert np.isfinite(out).all()
        return out
    def terms(self,arms,extra):
        self.arms=arms
        return self
    def items(self):
        for arm in self.arms:yield arm,self.get(arm)
    def seal(self):
        return {k:digest(v)for k,v in vars(self).items()if isinstance(v,np.ndarray)}
