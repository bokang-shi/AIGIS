"""Define endpoint-disjoint external development cohorts before fitting.

Each source is the original cluster/source_train.csv only. No outcomes are
read from its array and no additional split of either study is accessed.
"""
import sys,os,json,hashlib,csv,collections
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix
REFS={
 'bindingdb':('2f74b026d5e6fbe8fad9d806466923ba18b6f7be27e4d19ebd8974bd9036611e','6140de30c8c0d34880be13cc5dc4dae1d90f4b4071ff817bd3c89681982db67e'),
 'biosnap':('a6538d7e114fa0a114562b4b83cdd1199b3a54d329bbef626f03e05a6a4d0a0c','6296af6bd1222a351eaea12b827cd7c4298dbdce014371c6ce573f8f9042b11b')}
def sha(p):
    with p.open('rb')as f:return hashlib.sha256(f.read()).hexdigest()
def obtain(data,axes,name):
    rec,frame=REFS[name]
    p=data/name/'cluster/source_train.csv';q=axes/(name+'.npz')
    assert sha(p)==rec and sha(q)==frame
    with p.open('r',encoding='utf-8',newline='')as f:
        x=[(r['SMILES'],r['Protein'],int(r['drug_cluster']),int(r['target_cluster']))for r in csv.DictReader(f)]
    drug={};target={};d=[];t=[]
    for a,b,c,r in x:d.append(drug.setdefault(a,len(drug)));t.append(target.setdefault(b,len(target)))
    z={'drug':np.array(d),'t':np.array(t),'dc':np.array([r[2]for r in x]),'tc':np.array([r[3]for r in x])}
    with np.load(q,allow_pickle=False)as f:
        for k,v in z.items():np.testing.assert_array_equal(f[k],v)
    ids=[];bits=[]
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096)
    with rdBase.BlockLogs():
        for s in drug:
            mol=Chem.MolFromSmiles(s)
            if mol is None:
                ids.append(set());bits.append(None);continue
            large=max(Chem.GetMolFrags(mol,asMols=True),key=lambda a:a.GetNumHeavyAtoms())
            ids.append({Chem.MolToInchiKey(a)[:14]for a in [mol,large]}-{''})
            bits.append(gen.GetFingerprint(large))
    return z,ids,bits,list(target)

def similarities(a,b):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    m=CountVectorizer(analyzer='char',ngram_range=(4,4),lowercase=False,dtype=np.float32,binary=True)
    z=normalize(m.fit_transform(a+b))
    return (z[:len(a)]@z[len(a):].T).toarray()

def task(data,axes,dest):
    root=Path(dest)
    root.mkdir(exist_ok=True,parents=True)
    assert not (root/'signed.json').exists()
    A,B=REFS
    args={k:obtain(Path(data),Path(axes),k)for k in REFS}
    work={};meta={}
    pa,pb=args[A][-1],args[B][-1]
    prot=similarities(pa,pb)
    ca,cb=args[A][2],args[B][2]
    lookup=[x for x in cb if x is not None]
    which=np.array([i for i,x in enumerate(cb) if x is not None])
    chem=np.zeros((len(ca),len(cb)),np.float32)
    for i,x in enumerate(ca):
        if x is not None:chem[i,which]=DataStructs.BulkTanimotoSimilarity(x,lookup)
    for name,other,d,p in [(A,B,chem,prot),(B,A,chem.T,prot.T)]:
        z,ids,bits,seq=args[name]
        all_ids=set().union(*args[other][1])
        overlap=np.array([not x or not x.isdisjoint(all_ids)for x in ids])
        shared=np.isin(seq,args[other][-1])
        meta[name]=dict(molecules=len(ids),proteins=len(seq),source_records=len(z['drug']),
              undetermined=sum(not x for x in ids),chemical_matches=int(overlap.sum()),sequence_matches=int(shared.sum()))
        for rule,dlim,plim in [('distinct',.98,.98),('strict',.55,.60)]:
            bad_d=overlap|(d.max(1)>=dlim)
            bad_p=shared|(p.max(1)>=plim)
            c=z['dc'][bad_d[z['drug']]];r=z['tc'][bad_p[z['t']]]
            mask=~np.isin(z['dc'],c)&~np.isin(z['tc'],r)
            u=z['drug'][mask];v=z['t'][mask]
            assert len(u)>400 and not overlap[u].any()and not shared[v].any()
            assert d[u].max()<dlim and p[v].max()<plim
            result=dict(eligible=len(u),molecules=len(np.unique(u)),proteins=len(np.unique(v)),
                chemical_max=float(d[u].max()),sequence_max=float(p[v].max()),chemical_threshold=dlim,word_threshold=plim)
            print(name,rule,result,flush=True)
            meta[name][rule]=result
            work[name+'_'+rule]=np.flatnonzero(mask)
    file=root/'indices.npz'
    np.savez_compressed(file,**work)
    (root/'signed.json').write_text(json.dumps(dict(cohorts=meta,fingerprint=sha(file),panels=REFS,
        code=sha(Path(__file__)),rdkit=rdBase.rdkitVersion,source_outcomes=False),sort_keys=True,indent=1)+'\n',encoding='utf8')
    print('SIGNED',sha(root/'signed.json'))
if __name__=='__main__':task(*sys.argv[1:])
