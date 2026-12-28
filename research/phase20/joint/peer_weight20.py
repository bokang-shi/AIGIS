"""Vote over chemically nearby speakers and additional molecular-profile matches."""
from pathlib import Path
from types import SimpleNamespace as Box
import json
import numpy as np
import lightgbm as lgb
from scipy.sparse import csr_matrix
import peer_interest20 as descriptors
from peer_interest20 import probabilities as controls
from roster20 import sha,pin
from shared_target20 import ranked

ARMS=('active','chemical','reassigned','reports','conflict','recall','carrier')
WIDTH=descriptors.K


class Calibrator:
    """Load single-role fits for comparison or all four for unseen chemistry."""
    def __init__(self,path,digest,*,role='mean',threads=1):
        path=Path(path)
        stamp=json.loads(pin(path/'index.json',digest).read_text())
        if stamp['application']!=sha(__file__) or stamp['descriptor']!=sha(descriptors.__file__):
            raise ValueError('Unmatched pair scorer')
        if role not in (0,1,2,3,'mean') or not isinstance(threads,int) or threads<1:
            raise ValueError('Unknown role or worker count')
        self.role=role
        self.threads=threads
        self.models={}
        self.axis=np.asarray(stamp['axis'],'i2')
        if self.axis.shape!=(2117,) or not (np.diff(self.axis)>0).all():
            raise ValueError('Invalid Original target axis')
        for k in range(4) if role=='mean' else (role,):
            weights={}
            for key in ARMS:
                parts=stamp['files'][f'{k}_{key}']
                location=pin(path/(f'{k}_{key}.txt'),parts['sha'])
                model=lgb.Booster(model_file=str(location))
                if model.num_feature()!=len(descriptors.columns(key)):
                    raise ValueError('Invalid pair feature width')
                weights[key]=model
            self.models[k]=weights

    def estimates(self,x):
        forecasts=[estimate(v,x,self.threads)for v in self.models.values()]
        return np.mean(forecasts,axis=0,dtype='f8').astype('f')


def estimate(models,x,threads):
    answer=np.empty((len(x),len(ARMS)),'f')
    if len(x):
        for j,mode in enumerate(ARMS):
            columns=descriptors.columns(mode)
            for start in range(0,len(x),16384):
                stop=min(start+16384,len(x))
                values=np.ascontiguousarray(x[start:stop,columns],dtype='f')
                answer[start:stop,j]=models[mode].predict(values,num_threads=threads)
        if not (np.isfinite(answer).all()and answer.min()>=0 and answer.max()<=1):
            raise ValueError('Invalid response')
    return answer


def rotation(g,contacts):
    """Move the same scores to a shifted nonself molecular owner."""
    references=g.reference
    n=len(references)
    if n<=2:
        return contacts.copy()
    loc=np.full(int(g.omit.max())+1,-1,'i4')
    loc[g.omit[references]]=np.arange(n)
    left,col=np.nonzero(contacts>=0)
    own=loc[g.omit[left]]
    target=loc[g.omit[contacts[left,col]]]
    assert np.all(own>=0) and np.all(target>=0) and (own!=target).all()
    offset=target-(target>own)
    moved=(offset+(n-1)//2)%(n-1)
    updated=moved+(moved>=own)
    assert (updated!=own).all() and (updated!=target).all()
    out=contacts.copy()
    out[left,col]=references[updated]
    return out


def shape(edges,n,probabilities):
    if probabilities.shape!=(len(edges.rank),len(ARMS)):
        raise ValueError('Pair estimates do not align')
    contact=np.full((n,2*WIDTH),-1,'i4')
    contact[edges.left,edges.rank]=edges.right
    ok=contact>=0
    if ok.sum()!=len(edges.left)or np.any(contact==np.arange(n)[:,None]):
        raise ValueError('Invalid pairing')
    values={}
    for j,key in enumerate(ARMS):
        score=np.zeros(contact.shape,'f8')
        score[edges.left,edges.rank]=probabilities[:,j]
        values[key]=score
    return contact,values


def aggregate(p,contact,score,*,fixed=None,power=2):
    """Convert edge probabilities into a normalized nonnegative message."""
    if p.shape!=(len(contact),2117)or score.shape!=contact.shape:
        raise ValueError('Unmatched prediction axis')
    intensity=np.minimum(.85,score.max(1))if fixed is None else np.asarray(fixed,'f8')
    raw=np.where(contact>=0,score,0.)**power
    total=raw.sum(1)
    weight=raw/np.maximum(total,1.e-20)[:,None]
    intensity=np.where(total>0,intensity,0.)
    if intensity.min()<0 or intensity.max()>1 or not np.isfinite(weight).all():
        raise ValueError('Invalid library trust')
    chosen=contact>=0
    ptr=np.r_[0,np.cumsum(chosen.sum(1))].astype('i4')
    operator=csr_matrix((weight[chosen],contact[chosen],ptr),shape=(len(p),len(p)),copy=True)
    share=intensity[:,None]
    message=(1.-share)*p+share*(operator@p)
    np.testing.assert_allclose(message.sum(1),1.,atol=1.e-6,rtol=0.)
    return message.astype('f'),intensity


def scores(data,context,edges,estimates,*,controls_on=True):
    """No exposure or response measurements enter a supplied library."""
    p=data['protein']
    contact,v=shape(edges,len(p),estimates)
    score=v['active']
    only=np.zeros_like(score)
    only[:,:WIDTH]=score[:,:WIDTH]
    profile=score-only
    current=controls.project(p,context,'similarity')
    raw,weight=aggregate(p,contact,score)
    categories=dict(molecular=ranked(p),protein=ranked(current),shared=ranked(raw))
    def append(name,evidence,dist=p,links=contact,**options):
        categories[name]=ranked(aggregate(dist,links,evidence,**options)[0])
    append('chemical_search',only)
    append('conflict',score*(1.-v['conflict']))
    append('recall',v['recall'])
    if controls_on:
        append('profile_search',profile)
        append('geometry_model',v['chemical'])
        append('carrier_model',v['carrier'])
        append('reports',v['reports'])
        append('reports_compatible',v['reports']*(1.-v['conflict']))
        append('strong',score, fixed=np.minimum(.85,1.5*weight))
        append('fixed',score,fixed=context.p.share)
        append('same_search',only,fixed=context.p.share)
        append('linear',score,power=1)
        append('unweighted',(contact>=0).astype('f8'),fixed=weight,power=1)
        append('shifted',score,links=rotation(context.g,contact))
        active=np.zeros_like(score)
        picked=score.argmax(1)
        rows=np.arange(len(p))
        active[rows,picked]=score[rows,picked]
        append('single',active)
        append('reassigned_model',v['reassigned'])
        append('reassigned',v['reassigned'],dist=data['scrambled'])
        append('consensus',score,dist=data['consensus'])
        append('organic',score,dist=data['assigned'])
        categories['uniform_chemistry']=ranked(controls.project(p,context,'equal'))
        categories['projection']=ranked(controls.project(p,context,'projection'))
        categories['reassigned_protein']=ranked(controls.project(data['scrambled'],context,'similarity'))
        categories['posterior_mean']=ranked(.5*(raw+current))
    fraction=np.divide((profile**2).sum(1),np.maximum(1.e-20,(score**2).sum(1)))
    evidence=np.column_stack([context.p.share,weight,score.max(1),v['reports'].max(1),
           only.max(1),profile.max(1),fraction,context.v.peak])
    return Box(orders=categories,evidence=evidence)


def predict(fitted,f,*,find,gram,controls_on=False):
    if not np.array_equal(fitted.axis,f.axis) or fitted.role!=f.role:
        raise ValueError('Use aligned roles and target axes')
    if not f.use.any():
        return Box(positions=f.positions,use=f.use,orders={})
    direct=controls.direct(f.head,f.names,f.posterior)
    order=controls.propose(direct['assigned'])
    graph=controls.links.graph(f.fp,f.raw,f.neutral,order,find=find,gram=gram)
    features=descriptors.features(f.fp,direct,graph)
    estimates=fitted.estimates(features.traits)
    out=scores(direct,graph,features,estimates,controls_on=controls_on)
    return Box(positions=f.positions,use=f.use,orders={k:f.axis[v]for k,v in out.orders.items()},
               evidence=out.evidence,speakers=len(graph.g.reference))
