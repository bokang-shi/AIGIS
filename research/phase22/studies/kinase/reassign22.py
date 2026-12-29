"""Test the protein identities in the issued four-neighbour kinase correction."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import sys,hashlib
import numpy as np
from conditional22 import u,a,save,note,log,sha,norm,softmax
from io22 import load,signed

PIN='9afb30f9bfeac6d5cf9615dc63910a5938461dda6e84108b232435266106318d'
PARENT='kPartialB'
PLAN=Path(__file__).with_name('REASSIGN.md')
N=127


def receptor_and_forecasts():
    src=u.OUTPUT/PARENT
    receipt=signed(src/'verified.json',PIN)
    table=load(src/'conditional.npz',receipt['orders'],
               ['tournament','receptor_top_12','tight_concentrated_28','precision_soft_12'])
    path=u.b.FILES/'surface.npz'
    assert sha(path)==u.SCREEN
    with np.load(path,allow_pickle=False) as file:
        reg=u.Box(**{k:file[k]for k in u.REGION})
    return table,reg


def propagate(x,reg):
    x=x.astype('d')
    order=np.argsort(-x,axis=1,kind='stable')
    r=np.argsort(order,axis=1,kind='stable')
    def propagate_one(mat,k=4):
        val=mat[order[:,:k]].mean(1)
        den=np.where(r<k,1.-1./k,1.)
        return norm(val/den)
    def matrix(kind):
        field=(u.graph(reg,kind).astype('d')if isinstance(kind,str)else kind.astype('d'))
        field=np.maximum(0.,field)**4
        np.fill_diagonal(field,0.)
        return field
    family=reg.family
    K=matrix('aligned')
    # A prospective control for generic receptor popularity. Remove the
    # average incoming nomination from all other receptors for every column.
    avg=K.sum(0)/(len(K)-1.)
    distinct=K-avg
    np.fill_diagonal(distinct,0.)
    signals={'receptor':propagate_one(K),'centred':propagate_one(distinct)}
    for label,view in [('domain','domain'),('pocket','pocket'),('local_control','control'),
                       ('embedding',reg.modern_esm),('segment',reg.modern_esm_domain),
                       ('site',reg.modern_esm_sites),('cavity',reg.modern_esm_cavity),
                       ('pocket_profile',reg.relation_pocket),
                       ('family',np.equal.outer(family,family))]:
        signals[label]=propagate_one(matrix(view))
    # Fuse by requiring local agreement or by allowing complementary evidence.
    p=signals['pocket']; d=signals['domain']
    signals['corroborated']=np.sign(p)*np.where(p*d>0,np.minimum(np.abs(p),np.abs(d)),0.)
    signals['two_channel']=.5*(p+d)
    signals['multiscale']=np.mean([propagate_one(distinct,k)for k in (2,4,8,16)],0)
    hard=(r<4)*.25
    # Reuse the historical forecast only, without using a receiving assay mask.
    for n in range(2):
        v=propagate_one(distinct)
        w=softmax(norm(x+.35*v),axis=1)
        denom=1.-(.75*hard+.25*w)
        v=norm(((.75*hard+.25*w)@distinct)/denom.clip(.1))
        distinct=K-np.minimum(1.,avg*(n+2))
        np.fill_diagonal(distinct,0.)
        signals['feedback'+str(n)]=v
    return K,signals,order,r


def run(folder):
    base,reg=receptor_and_forecasts()
    dest=u.OUTPUT/folder
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'issued.json').exists()
    x=base['tournament'].astype('d')
    K,fields,order,r=propagate(x,reg)
    out={'tournament':base['tournament'],'tight':base['tight_concentrated_28'],'precision':base['precision_soft_12']}
    for name,v in fields.items():
        out[name+'_12']=(x+.12*v).astype('f')
    check=base['receptor_top_12']
    z=out['receptor_12']
    assert np.max(np.abs(check-z))<1.e-6
    assert np.array_equal(np.argsort(-z,axis=1,kind='stable')[:,:10],
                          np.argsort(-check,axis=1,kind='stable')[:,:10])
    out['receptor_12']=check
    shifted=base['tight_concentrated_28'].astype('d')-x
    out['hybrid']=(x+.12*fields['receptor']+.5*shifted).astype('f')
    out['hybrid_centred']=(x+.12*fields['centred']+.5*shifted).astype('f')
    out['conditional_agreement']=(x+.12*fields['receptor']+
          np.where(shifted*fields['receptor']>0,.5*shifted,0.)).astype('f')
    out['receptor_then_precision']=(x+.12*fields['receptor']+
          np.where(r>=4,shifted,0.)).astype('f')
    f=reg.family
    assert f.shape==(424,)
    clusters=[np.flatnonzero(f==item) for item in np.unique(f)]
    rng=np.random.default_rng(144337)
    instructions=[]
    for kind in ['global','family']:
        for i in range(N):
            j=np.arange(len(f))
            for ids in ([j.copy()] if kind=='global' else clusters):
                j[ids]=rng.permutation(ids)
            key=kind+'_'+str(i).zfill(3)
            instructions.append((key,j))
    def make(task):
        key,j=task
        values=K[np.ix_(j,j)][order[:,:4]].mean(1)
        scores=(x+.12*norm(values/np.where(r<4,.75,1.))).astype('f')
        return key,scores,int((j!=np.arange(len(j))).sum()),hashlib.sha256(scores.tobytes()).hexdigest()
    candidate=save(dest/'forecasts.npz',**out)
    with ThreadPoolExecutor(max_workers=10)as pool:
        shuffled={k:(v,m,h) for k,v,m,h in pool.map(make,instructions)}
    assert len(shuffled)==N*2
    proof=note(dest/'locked.json',dict(previous=PIN,plan=sha(PLAN),code=sha(__file__),
        table=candidate,permutations={k:(m,h)for k,(v,m,h)in shuffled.items()},
        targets_before_evaluation=424,labels=False))
    # Use common outcomes after issuing and fingerprinting all scores.
    refs=a.references()
    pairs=[('receptor_12',k)for k in ['tournament','domain_12','pocket_12','local_control_12',
                  'centred_12','family_12','ppb4_max','ppb3_mean']]
    pairs+=[(k,'tournament')for k in out if k!='tournament']
    pairs+=[(k,'receptor_12') for k in out if k!='receptor_12']
    a.evaluate(dest,out,refs,dict(locked=proof),list(dict.fromkeys(pairs)))
    obs=u.observed(); rows=[]
    for key,(v,m,h) in shuffled.items():
        entries=[]
        u.b.series(entries,obs.y,v,obs.published,obs.study,key)
        rows.extend([dict(**item,moved=m)for item in entries])
    u.b.table(dest/'controls.tsv',rows)
    note(dest/'verified.json',dict(summary=sha(dest/'summary.json'),n=len(rows),
        controls=sha(dest/'controls.tsv'),locked=proof,complete=True,development=True))
    log('CONTROLLED',len(rows),len(out))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    with threadpool_limits(2,user_api='blas'):run(sys.argv[1])
