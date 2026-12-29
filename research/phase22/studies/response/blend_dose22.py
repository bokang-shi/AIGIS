"""Transport a historical dose-panel specialist to a complete response forecast.

The 215-column correction may borrow strength from other receptors by way
of a signed ligand-independent kernel. No knowledge of the evaluation
mask, publication membership, matched endpoint or assay outcomes enters a
prediction or its confidence gate. The default predictors are unchanged.
"""
from pathlib import Path
import numpy as np
import sys,os,json,hashlib
from scipy.special import expit
from scipy.stats import rankdata
from paired_dose22 import data,ROOT,CARD,SEED,sha,write,say,z

HOME=ROOT/'results/response'
PRIOR='d0c1c27cc7a6f5bcbf11aef98e0ced2c7ed4c5852ee2aaf4d7957689c86922a6'
def stamp(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()

def base():
    p=HOME/'reference.npz'
    assert sha(p)==PRIOR
    with np.load(p,allow_pickle=False)as f:return {k:f[k].astype('d')for k in ['moleculeV','choice','paired']}

def connect(d,anchors):
    f=np.asarray(d['biology'],'d')
    lookup=np.arange(len(f))
    lookup[anchors]=np.random.default_rng(SEED).permutation(anchors)
    for key,V in [('native',f),('permuted',f[lookup]),('sequence',d['sequence']),('control',d['decoy'])]:
        rel=np.asarray(V,'d')@np.asarray(V[anchors],'d').T
        rel=np.clip(rel,0.,1.)
        rel[anchors,np.arange(len(anchors))]=0.
        votes=np.maximum(rel-.14,0.)**3
        votes/=votes.sum(1,keepdims=True).clip(.0001)
        strength=expit(13.*(rel.max(1)-.47))
        yield key,votes,strength

def unique(u):
    out=[]
    for key in u:
        if key not in out:out.append(key)
    return out

def forecasts(folder):
    meta=json.loads((folder/'ready.json').read_bytes())
    assert meta['inputs']==CARD and not meta['diagnostic_labels']
    assert sha(folder/'transfer.npz')==meta['packet']
    d=data()
    with np.load(folder/'transfer.npz')as f:
        src={k:f[k].astype('d')for k in meta['predictions']}
        j=f['targets'];maximum=f['maximum']
    assert np.array_equal(j,d['targets'])and len(j)==215
    assert all(x.shape==(573,215)and np.isfinite(x).all()for x in src.values())
    prior=base()
    q,p,m=[prior[key]for key in ('choice','paired','moleculeV')]
    assert q.shape==(573,2607)
    u,v,w=z(q),z(p),z(m)
    roots={'question':u,'profile':z(.55*v+.45*w),'rev':m/m.std(),'pair':p/p.std()}
    for k,x in roots.items():yield 'base_'+k,x
    kn=expit((maximum[:,None]-.25)*13.)
    # Chemical and predicted affinities are available for every receiving drug.
    f=np.mean(np.sort(u[:,j],axis=1)[:,-12:],axis=1,keepdims=True)
    ready=expit((f-1.25)*2.)
    gate=(.2+.8*kn)*(.35+.65*ready)
    def project(x,kind):
        if kind=='diff':
            c=x-x.mean(1,keepdims=True)
        elif kind=='rank':
            c=rankdata(x,axis=1)
        else:c=x
        return z(c) if kind!='scale'else c
    for name,x in src.items():
        # Each method's within-panel ranks enter a graded replacement.
        # Affine transformation of the forecast retains the base kinase range.
        b=z(x)
        result=u.copy()
        result[:,j]=u[:,j]+.45*(b-z(u[:,j]))*u[:,j].std(1,keepdims=True)
        yield 'query_'+name,result
        if not name.startswith(('uniform','view','sim_discordance')):
            y=m.copy()
            # Paired interaction residual after cancelling compound offsets.
            y[:,j]+=m.std()*gate*.56*(b-z(m[:,j]))
            yield 'turn_'+name,y
    versions=['sim_response','sim_inferred','near_response','scrambled_sim_response','scrambled_sim_inferred']
    plus=['select_raw','receptor_dose','receptor_raw','interaction','extra','forest','select_order','inhibition']
    g=[s for s in plus if s in src]
    src['ensemble']=np.mean([z(src[s])for s in g],axis=0)
    for name in unique(versions+['ensemble','select_raw','receptor_raw','select_order']):
        x=src[name]
        for key,root in roots.items():
            y=root[:,j]
            for kind in ['diff','rank']:
                correction=project(x,kind)-z(y)
                for style,h in [('gated',.83*gate),('broad',.78),('mild',.18)]:
                    residual=root.copy()
                    residual[:,j]+=h*correction*y.std(1,keepdims=True)
                    yield '_'.join([key,kind,style,name]),residual
    # Receptor message passing, once each for the predicted and historical panel.
    for style,vote,strength in connect(d,j):
        for key in ['rev','profile','question']:
            root=roots[key];y=root[:,j]
            for name in ['sim_response','ensemble']:
                x=src[name]
                prior=z(y)
                diff=z(x)-prior
                transported=diff@vote.T
                select=transported*strength[None,:]
                select[:,j]=.75*diff+.25*select[:,j]
                out=root+.48*select*gate
                yield '_'.join([key,'across',style,name]),out
                # Without any dose transfer, smooth the base predictor over an identical graph.
                if name=='sim_response':
                    correction=(z(y)@vote.T)*strength[None,:]
                    yield '_'.join([key,'profileonly',style]),root+.25*gate*correction
def run(label,dst):
    from threadpoolctl import threadpool_limits
    folder=HOME/label
    out=HOME/dst
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'issued.json').exists()
    recipe=dict(source=sha(Path(__file__)),upstream=sha(Path(__file__).parent/'paired_dose22.py'),model=sha(folder/'ready.json'),reference=PRIOR,
                inputs=CARD,label=label,shape=[573,2607],measurement_mask=False,held_labels=False)
    with threadpool_limits(limits=2):
        book={}
        for k,x in forecasts(folder):
            assert k not in book and list(x.shape)==recipe['shape']and np.isfinite(x).all()
            book[k]=stamp(x)
        write(out/'issued.json',dict(recipe,predictions=book))
    say('ISSUED',len(book),sha(out/'issued.json'))

if __name__=='__main__':run(*sys.argv[1:])
