"""Unlabelled-library extension applied identically to frozen kinase systems.

Each study uses the corresponding held-panel forecasts for every molecule.
No data from the held response mask enter the issued order. The same ten
positions, aliases, molecular similarity and maximum peer count apply to all methods.
"""
import argparse,sys,os,time,json,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.stats import rankdata
from scipy.special import expit
from rdkit import Chem,rdBase,DataStructs
from rdkit.Chem import rdFingerprintGenerator as fp
from rdkit.Chem.Scaffolds import MurckoScaffold
import screen19 as b
from listed22 import prefix,fields,PINS
from threadpoolctl import threadpool_limits
SEED=122948
PANELS=('study','batch8','batch32','batch64','series32','other_scaffold','mixed','remote','random','mixed32')
METHODS=('ppb3_mean','ppb4_max','learned_dynamic','pool_full0.15','merged_full','rewired_full')
ALGORITHMS=('mean','rank','similarity','consensus','centred','unsigned','margin','transfer','contrast')
N=947
def stamp(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def distance(p):
    seq=prefix(p,'text',63869)
    fps=[fp.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),
         fp.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),
         fp.GetRDKitFPGenerator(fpSize=2048,maxPath=6)]
    keys=[];scaf=[];vectors=[[]for g in fps]
    for smiles in seq:
        raw=Chem.MolFromSmiles(str(smiles))
        mol=max(Chem.GetMolFrags(raw,asMols=True),key=lambda v:v.GetNumHeavyAtoms())
        Chem.AssignStereochemistry(mol,cleanIt=True,force=True)
        ident=Chem.MolToInchiKey(mol)[:14]
        assert len(ident)==14
        keys.append(ident)
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        scaf.append(scaffold or 'acyclic')
        for k,g in enumerate(fps):vectors[k].append(g.GetFingerprint(mol))
    matrix=np.zeros((N,N),'d')
    for weight,v in zip([.56,.24,.20],vectors):
        for i,f in enumerate(v):
            matrix[i]+=weight*np.asarray(DataStructs.BulkTanimotoSimilarity(f,v))
    assert np.allclose(matrix,matrix.T)and np.allclose(matrix.diagonal(),1.)
    return matrix,np.asarray(keys),np.asarray(scaf)

def source(a):
    pins={k:v for k,v in PINS.items()if k in ('controls','current','ligands','surface')}
    for k,h in pins.items():assert b.sha(getattr(a,k))==h
    study=prefix(a.surface,'study');group=prefix(a.surface,'group')
    omitted=np.full(N,-1)
    with np.load(a.surface,allow_pickle=False)as z:
        common=z['published']
        assert common.dtype==bool and common.sum()==364
        for j,k in enumerate(b.FOLDS):
            train=z['training_'+k];hold=z['held_'+k]
            assert (omitted[hold]==-1).all()
            assert not np.intersect1d(train,hold).size and train.max()<N and hold.max()<N
            for x in (study,group):assert not np.intersect1d(x[train],x[hold]).size
            omitted[hold]=j
    assert (omitted>=0).all()
    for k in b.STUDIES:assert len(np.unique(omitted[study==k]))==1
    methods=fields(a.controls,*METHODS[:3])
    methods.update(fields(a.current,*METHODS[3:]))
    data={k:v[:,common].astype('f')for k,v in methods.items()}
    assert all(x.shape==(N,364)and np.isfinite(x).all()for x in data.values())
    assert min(data[k].min()for k in METHODS[:2])>0
    sim,owner,scaf=distance(a.ligands)
    return NS(pins=pins,common=common,fold=omitted,study=study,group=group,data=data,sim=sim,owner=owner,scaf=scaf)

def setup(v,layout):
    # Exact parent connectivities receive only one vote. No additional
    # representation of a duplicate is used in the same receiving library.
    assignment=v.fold if layout in ('mixed','mixed32')else v.study
    rng=np.random.default_rng(SEED+PANELS.index(layout))
    block=np.zeros(N,'i4')
    for j,s in enumerate(np.unique(assignment)):
        ids=np.flatnonzero(assignment==s)
        if layout in ('batch8','batch32','batch64','mixed32','series32'):
            count={'batch8':8,'batch32':32,'batch64':64,'mixed32':32,'series32':32}[layout]
            order=rng.permutation(ids)
            if layout=='series32':
                parts=[]
                while len(order):
                    choose=np.argsort(-v.sim[order[0],order],kind='stable')
                    parts.extend(order[choose[:count]].tolist())
                    order=order[choose[count:]]
                order=np.array(parts)
            block[order]=(j+1)*1000+np.arange(len(order))//count
        else:block[ids]=(j+1)*1000
    n=np.zeros(N,'i4');rows=[];cols=[];similar=[]
    for a in np.unique(block):
        ids=np.flatnonzero(block==a)
        owners,where=np.unique(v.owner[ids],return_index=True)
        candidates=ids[where]
        for i in ids:
            eligible=v.owner[candidates]!=v.owner[i]
            if layout=='other_scaffold':eligible&=v.scaf[candidates]!=v.scaf[i]
            index=candidates[eligible]
            if layout=='random':index=rng.permutation(index)
            else:
                mult=1 if layout=='remote'else -1
                index=index[np.argsort(mult*v.sim[i,index],kind='stable')]
            index=index[:12]
            assert len(np.unique(v.owner[index]))==len(index) and np.all(v.fold[index]==v.fold[i])
            assert not np.any(v.owner[index]==v.owner[i])
            n[i]=len(index);rows.extend([i]*n[i]);cols.extend(index);similar.extend(v.sim[i,index])
    i,j=np.array(rows,'i4'),np.array(cols,'i4')
    similarity=np.asarray(similar)
    def norm(w):
        return (w/np.bincount(i,weights=w,minlength=N)[i].clip(1.e-9)).astype('f')
    equal=norm(np.ones_like(similarity))
    weights=norm((similarity+.015)**3)
    strength=np.bincount(i,weights=weights*similarity,minlength=N)
    rows=[]
    for k in b.STUDIES:
        mask=v.study==k
        size=np.bincount(block)[block][mask]
        rows.append(dict(layout=layout,study=k,n=mask.sum(),libraries=len(np.unique(block[mask])),
           min_size=size.min(),max_size=size.max(),mean_size=size.mean(),owners=len(np.unique(v.owner[mask])),
           min_peers=n[mask].min(),mean_peers=n[mask].mean(),no_peers=int((n[mask]==0).sum()),
           mean_similarity=float(strength[mask].mean())))
    return NS(i=i,j=j,s=similarity,n=n,block=block,weights=weights,equal=equal,strength=strength,
           summary=rows,digest=stamp(np.column_stack([i,j,similarity,weights,equal])))

def zscore(s):
    return ((s-s.mean(1,keepdims=True))/s.std(1,keepdims=True).clip(.00001)).clip(-6.,9.)
def send(x,c):
    from scipy.sparse import csr_matrix
    def matrix(w):return csr_matrix((w,(c.i,c.j)),shape=(N,N),dtype='f')
    scale=zscore(x)
    ranks=rankdata(-x,method='average',axis=1).astype('f')
    votes=1./(ranks+4.)
    # Fixed pre-specified scale for retaining individual predictions.
    rank=zscore(votes)
    count=matrix(c.equal);weighted=matrix(c.weights)
    signal=weighted@rank
    signs=weighted@scale
    data={}
    data['mean']=.65*x+.35*(count@x)
    data['rank']=.65*rank+.35*(count@rank)
    data['similarity']=.65*rank+.35*signal
    data['consensus']=.62*scale+.38*zscore(.5*signal+.5*signs)
    data['unsigned']=.64*scale+.36*zscore(weighted@(ranks<=10).astype('f'))
    # A target's prevalence among other members of this library.
    xx=c.block
    prior=np.zeros_like(scale)
    for s in np.unique(xx):
        ids=np.flatnonzero(xx==s)
        first=np.unique(c.keys[ids],return_index=True)[1]
        members=ids[first]
        _,inverse=np.unique(c.keys[ids],return_inverse=True)
        if c.scaffold is not None:
            for scaffold in np.unique(c.scaffold[ids]):
                ix=ids[c.scaffold[ids]==scaffold]
                subset=members[c.scaffold[members]!=scaffold]
                if len(subset):prior[ix]=rank[subset].mean(0)
        elif len(members)>1:
            prior[ids]=(rank[members].sum(0)-rank[members][inverse])/(len(members)-1)
    data['centred']=.70*scale+.30*zscore(signal-prior)
    overlap=(np.minimum(votes[c.i],votes[c.j]).sum(1)/votes.sum(1)[c.i]).clip(0.,1.)
    w=c.weights*(.10+overlap**3)
    w/=np.bincount(c.i,weights=w,minlength=N)[c.i].clip(1.e-10)
    reliability=matrix(w)
    p=reliability@scale
    g=expit((c.strength[:,None]-.24)*13.)
    support=reliability@(ranks<=12).astype('f')
    certainty=expit(2.*(scale-2.1))
    data['margin']=scale+.56*g*(p-scale)*(1.-.5*certainty)
    data['transfer']=scale+.41*g*zscore(.45*p+.35*signal+.20*zscore(support))
    data['contrast']=scale+.54*g*zscore(.4*p+.6*signal-.75*prior)
    assert set(data)==set(ALGORITHMS)
    for k,data0 in data.items():
        y=data0.astype('f')
        y[c.n==0]=x[c.n==0]
        assert np.isfinite(y).all()
        yield k,y

def generate(v,report):
    for key,x in v.data.items():yield ('single',key,'independent'),x
    for layout in PANELS:
        c=setup(v,layout)
        c.keys=v.owner;c.scaffold=v.scaf if layout=='other_scaffold'else None
        report[layout]=(c.summary,c.digest)
        for m,x in v.data.items():
            for label,pred in send(x,c):yield (layout,m,label),pred

def issue(a,v):
    stats={};forecasts={}
    for key,z in generate(v,stats):
        forecasts['/'.join(key)]=stamp(z)
    assert len(forecasts)==len(METHODS)*(1+len(PANELS)*len(ALGORITHMS))
    graph={k:d for k,(_,d)in stats.items()}
    b.table(a.out/'libraries.tsv',[r for rows,_ in stats.values()for r in rows])
    doc=dict(source=b.sha(Path(__file__)),inputs=v.pins,methods=METHODS,library=PANELS,operators=ALGORITHMS,
      indexes=stamp(v.common),edges=graph,predictions=forecasts,seed=SEED,chemistry=rdBase.rdkitVersion,
      scoring_mask=False,labels=False,libraries=b.sha(a.out/'libraries.tsv'))
    b.write(a.out/'issued.json',doc)
    print('Issued',len(forecasts),b.sha(a.out/'issued.json'),flush=True)


def judging(v,y,order):
    # The response mask is used only by the score function. Tied scores are
    # integrated over the complete block even where it crosses position ten.
    z=np.zeros(y.shape,'f')
    z[:,v.common]=order
    return b.evaluate(y,z,v.common)

def contrasts(v,scores):
    comparisons=[]
    for alt in METHODS:
        for f in ('mean','rank','similarity','transfer','contrast'):
            first=('study',alt,f)
            comparisons.append((first,('single',alt,'independent'),'library'))
            for peer in METHODS[:2]:
                if alt not in METHODS[:2]:
                    comparisons.append((first,('study',peer,f),'matched'))
        if alt not in METHODS[:2]:
            for peer in METHODS[:2]:
                comparisons.append((('single',alt,'independent'),('single',peer,'independent'),'baseline'))
    for layout in ['study','series32','batch32','other_scaffold','mixed','remote','random']:
        for f in ('similarity','transfer'):
            comparisons.append(((layout,'merged_full',f),(layout,'rewired_full',f),'alignment'))
            for m in METHODS:
                if layout!='study':
                    comparisons.append(((layout,m,f),('single',m,'independent'),'layout'))
    def ci(x):return np.quantile(x,[.025,.975])
    reps=4096
    groups,indices=np.unique(v.group,return_inverse=True)
    rng=np.random.default_rng(SEED+1000)
    w=rng.multinomial(len(groups),np.full(len(groups),1./len(groups)),size=reps).astype('d')
    rows=[]
    for metric in ['map10','recall','hit1','hits','auroc','mcc10']:
        k=b.METRICS.index(metric)
        base=next(iter(scores.values()))
        valid=base[:,0 if metric=='hits'else 1]>0
        if metric in ('auroc','mcc10'):valid &= base[:,1]<base[:,0]
        if metric=='mcc10':valid &= base[:,0]>10
        D=np.column_stack([scores[x][:,k]-scores[y][:,k]for x,y,_ in comparisons])
        slices={};perstudy={};gain={};loss={}
        for study in b.STUDIES:
            mask=(v.study==study)&valid
            c=np.zeros((len(groups),D.shape[1]),'d')
            np.add.at(c,indices[mask],D[mask])
            n=np.bincount(indices[mask],minlength=len(groups))
            count=w@n
            assert n.sum()>0
            slices[study]=np.divide(w@c,count[:,None],out=np.full((reps,len(comparisons)),np.nan),where=count[:,None]>0)
            perstudy[study]=D[mask].mean(0)
            gain[study]=(D[mask]>1.e-10).sum(0);loss[study]=(D[mask]<-1.e-10).sum(0)
        for name,sets in [(j,[j])for j in b.STUDIES]+[('equal_study',b.STUDIES),('pkis2_hms_kirhub',['pkis2','hms','kirhub'])]:
            d=np.mean([perstudy[j]for j in sets],axis=0)
            interval=np.nanquantile(np.mean([slices[j]for j in sets],axis=0),[.025,.975],axis=0)
            g=sum(gain[j]for j in sets);l=sum(loss[j]for j in sets)
            mask=valid&np.isin(v.study,sets)
            for i,(first,second,kind)in enumerate(comparisons):
                rows.append(dict(study=name,metric=metric,kind=kind,test='/'.join(first),reference='/'.join(second),
                    n=int(mask.sum()),groups=len(np.unique(indices[mask])),gain=g[i],loss=l[i],delta=d[i],
                    lower=interval[0,i],upper=interval[1,i]))
    return rows

def grade(a,v):
    doc=b.read(a.out/'issued.json')
    assert doc['source']==b.sha(Path(__file__)) and doc['inputs']==v.pins
    assert doc['libraries']==b.sha(a.out/'libraries.tsv') and stamp(v.common)==doc['indexes']
    y=fields(a.surface,'y')['y']
    assert y.shape==(N,424)
    scores={};rows=[];stats={}
    for key,order in generate(v,stats):
        assert doc['predictions']['/'.join(key)]==stamp(order)
        r=judging(v,y,order)
        if scores:assert np.array_equal(r[:,:2],next(iter(scores.values()))[:,:2])
        scores[key]=r
        part={s:b.summary(r[v.study==s])for s in b.STUDIES}
        for title,sets in [('equal_study',b.STUDIES),('pkis2_hms_kirhub',['pkis2','hms','kirhub'])]:
            part[title]={k:(sum if k not in b.METRICS[2:]else np.mean)([part[j][k]for j in sets])for k in part['pkis1']}
        if key==('single','ppb3_mean','independent'):
            assert abs(part['pkis1']['map10']-.5998045964705235)<1.e-10
        for s,x in part.items():
            rows.append(dict(study=s,layout=key[0],method=key[1],operator=key[2],**x))
    assert {k:d for k,(_,d)in stats.items()}==doc['edges']
    assert len(scores)==len(doc['predictions'])
    b.table(a.out/'scores.tsv',rows)
    paired=contrasts(v,scores)
    b.table(a.out/'paired.tsv',paired)
    b.write(a.out/'verified.json',dict(source=doc['source'],issued=b.sha(a.out/'issued.json'),n=len(scores),
        inputs=v.pins,tables={k:b.sha(a.out/(k+'.tsv'))for k in ('scores','libraries','paired')},
        groups=len(np.unique(v.group)),uncertainty='4096 paired clusters, fixed library and fits, exploratory'))
    print('Complete',len(rows),len(paired),b.sha(a.out/'verified.json'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in (*PINS,'out'):parser.add_argument('--'+key,type=Path,required=key in ('controls','current','ligands','surface','out'))
    parser.add_argument('--step',choices=['both','issue','grade'],default='both')
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        data=source(opt)
        if opt.step!='grade':issue(opt,data)
        if opt.step!='issue':grade(opt,data)
