"""Local polar environments for historical receptor-pair experts.

The representation keeps immediate substituent chemistry and where polar
groups lie around a ring. Distal groups can change without erasing a local
binding clue. No receptor identity, response or test study is used here.
Every molecule is transformed independently, before any pair fit.
"""
from identify22 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
import gc,sys,argparse
DATA=OUT/'retrospective/epitopes'
LOCATION=DATA/'local'
STEP=672
KINDS=('atom','hetero','ring','surface','edges','anatomy')
ORIGIN='71e619c24952e42849a40b481492e0f5514e64ab3035f4233ebcb55fe2377bf0'

@lru_cache(maxsize=65000)
def key(value):
    return int.from_bytes(hashlib.blake2b(value.encode('ascii'),digest_size=8).digest(),'little')
def canonical(v):
    a=v+v
    return min(min(tuple(x[i:i+len(v)])for i in range(len(v)))for x in (a,a[::-1]))
def atom_type(a):
    number=a.GetAtomicNum()
    positive=a.GetFormalCharge()
    atom=a.GetSymbol()
    h=a.GetTotalNumHs(includeNeighbors=True)
    if positive:return atom+('+'if positive>0 else'-')
    if number==6:return 'a'if a.GetIsAromatic()else'c'
    if number in (9,17,35,53):return 'X'
    if number in (7,8,16,15,34):
        return atom+('H'if h else'')
    return '*'
def element(a):
    return a.GetSymbol()+('a'if a.GetIsAromatic()else'')
def arms(atoms,elements,chem,adj,i):
    carbon=lambda v:v in ('a','c')
    handles=[]
    for j in adj[i]:
        if carbon(chem[j]):
            others=''.join(sorted(chem[x]for x in adj[j]if x!=i and not carbon(chem[x])))
            handles.append(chem[j]+'_'+others)
        else:handles.append(chem[j])
    return ':'.join(sorted(handles))
def mol(text):
    from rdkit import Chem
    m=Chem.MolFromSmiles(text.decode())
    assert m is not None and m.GetNumAtoms()
    elements=[element(a)for a in m.GetAtoms()]
    chem=[atom_type(a)for a in m.GetAtoms()]
    atoms=list(m.GetAtoms())
    neighbors=[[b.GetIdx()for b in atom.GetNeighbors()]for atom in atoms]
    in_ring=[a.IsInRing()for a in atoms]
    def atom(v):
        a=atoms[v]
        return chem[v]+('%d%d%d'%(a.GetDegree(),a.GetTotalNumHs(includeNeighbors=True),int(in_ring[v])))
    main=[atom(i)for i in range(len(atoms))]
    result=[Counter()for k in KINDS]
    def mark(j,*fields):
        result[j][key('/'.join(fields))]+=1
    ring_body=('a','c')
    def collapse(t):
        if t in ('OH','NH','SH'):return 'd'
        if t in ('N','O','S','P'):return 'p'
        if t in ('a','c'):return 'h'
        if t=='X':return 'x'
        return 'e'
    polar=[collapse(c)for c in chem]
    extra=[arms(atoms,elements,chem,neighbors,i)for i in range(len(atoms))]
    for i,x in enumerate(atoms):
        adj=neighbors[i]
        body=sorted(chem[k]for k in adj)
        mark(0,'env',main[i],*body)
        mark(0,'atom',chem[i],*body)
        mark(0,'env2',chem[i],extra[i])
        if polar[i]in ('d','p','e'):
            mark(1,'polar',chem[i],extra[i])
            for j in adj:
                mark(1,'one',chem[i],main[j],extra[j])
                for k in neighbors[j]:
                    if k==i:continue
                    mark(1,'two',chem[i],main[j],main[k])
                    mark(1,'extended',chem[i],main[j],main[k],extra[k])
        if in_ring[i]:continue
        for j in adj:
            mark(4,'boundary',main[i],main[j],extra[j])
            mark(4,'shape',polar[i],main[i],polar[j],main[j])
            if in_ring[j]:
                mark(4,'branch',main[j],extra[i])
                for k in neighbors[j]:
                    if k!=i and in_ring[k]:mark(4,'fork',chem[i],main[j],chem[k],extra[k])
    rings=[list(r)for r in m.GetRingInfo().AtomRings()]
    for ring in rings:
        size=len(ring)
        if size<3 or size>24:continue
        inside=set(ring)
        backbone=[chem[i]for i in ring]
        category='.'.join(canonical(backbone))
        out=[[v for v in neighbors[i]if v not in inside]for i in ring]
        terminal=[':'.join(sorted(chem[v]for v in ext))or'_'for ext in out]
        loose=[':'.join(sorted(polar[v]for v in ext))or'_'for ext in out]
        donor=['D'if any(polar[v]=='d'for v in ext)else'.'for ext in out]
        hydro=[''.join(sorted(c for c in [chem[v]for v in ext]if c in ('NH','OH','SH')))or'.'for ext in out]
        distant=[]
        for ext in out:
            polar_two=[polar[z]for v in ext for z in neighbors[v]if z not in inside]
            distant.append(''.join(sorted(x for x in polar_two if x in ('d','p','e')))or'.')
        mark(5,'ring',category)
        for k,near in enumerate([terminal,loose,donor,hydro,distant]):
            labels=[x+'_'+y for x,y in zip(backbone,near)]
            mark(3,'occupancy',str(k),*canonical(labels))
            mark(3,'subset',str(k),category,*sorted(near))
        for j,i in enumerate(ring):
            if out[j]:
                mark(2,'attachment',category,chem[i],terminal[j])
                mark(2,'group',category,loose[j],distant[j])
                mark(2,'boundary',category,chem[i],terminal[j],extra[i])
            if chem[i]in ring_body and not out[j]:continue
            for l in range(j+1,size):
                k=ring[l]
                if chem[k]in ring_body and not out[l]:continue
                delta=str(min(l-j,size+j-l))
                a,b=sorted([backbone[j]+'_'+terminal[j],backbone[l]+'_'+terminal[l]])
                mark(2,'separation',category,delta,a,b)
                mark(2,'family',str(size),delta,a,b)
                a,b=sorted([backbone[j]+'_'+loose[j],backbone[l]+'_'+loose[l]])
                mark(3,'face',category,delta,a,b)
                if donor[j]=='D'or donor[l]=='D':
                    mark(3,'polar',category,delta,a,b)
        mark(5,'composition',category,*sorted(polar[i]for ext in out for i in ext))
    for tag in ('d','p','e','x'):
        mark(5,'count',tag,str(min(12,polar.count(tag))))
    for j,r in enumerate(result):
        if not r:mark(j,'absent')
    return result
def block(item):
    from rdkit import rdBase
    index,texts=item
    path=LOCATION/f'part{index:03d}.npz'
    stamp=digest_text(texts)
    if path.with_suffix('.json').is_file():
        m=file(path.with_suffix('.json'))
        assert m['source']==sha(Path(__file__))and m['structures']==stamp
        return index,sha(check(path,m['packet']))
    with rdBase.BlockLogs():
        entries=[mol(t)for t in texts]
    y={}
    for j,name in enumerate(KINDS):
        v=[d[j]for d in entries]
        y[name+'_count']=np.asarray([len(t)for t in v],'i4')
        y[name+'_item']=np.fromiter((a for t in v for a in sorted(t)),dtype='u8')
        y[name+'_weight']=np.fromiter((t[a] for t in v for a in sorted(t)),dtype='u2')
        assert len(y[name+'_item'])==y[name+'_count'].sum()
    npz(path,**y)
    h=sha(path)
    report(path.with_suffix('.json'),dict(source=sha(Path(__file__)),structures=stamp,packet=h))
    return index,h
def digest_text(block):return hashlib.sha256(b'\n'.join(block)).hexdigest()
def run(threads):
    import rdkit
    p=check(DATA/'panel.json',ORIGIN);m=file(p)
    addr=read(check(p.with_suffix('.npz'),m['slots']),'address')['address']
    assert sig(addr)==m['data']['address']and len(addr)==60505
    bank=molecules();texts=[bank[v]for v in addr];del bank
    guard()
    chunks=list(enumerate([texts[i:i+STEP]for i in range(0,len(texts),STEP)]))
    results={};t=time.time()
    with ProcessPoolExecutor(max_workers=threads)as pool:
        for j,h in pool.map(block,chunks):
            results['part%03d.npz'%j]=h
            if j%8==0:log('inventory',j,len(chunks),round(time.time()-t,1))
    report(LOCATION/'complete.json',dict(source=sha(Path(__file__)),input=ORIGIN,bank=WIDE,roster=QUERIES,methods=KINDS,
        structures=digest_text(texts),count=len(texts),rdkit=rdkit.__version__,packets=results))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--threads',type=int,default=4)
    run(a.parse_args().threads)
