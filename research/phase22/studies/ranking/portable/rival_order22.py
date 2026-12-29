"""Held-role risk-aware ordering on a fixed ten-target output.

This module accepts the native active, reported and conditional heads,
the existing portable receptor priors and a graph nomination. Leave-owner
out community routes are optional and used only for the Joint models.
Every response is produced from the submitted evidence and fitted trees.
"""
from types import SimpleNamespace as NS
import numpy as np

S = 2117
WIDTH = 24
ROUTES = ('community','tight','balanced','atomic')

def take(x, idx):
    return np.take_along_axis(x, idx, axis=1)

def build(eligible, ids, probability, proposal, prior, routes=None):
    eligible, ids, probability, proposal, prior = map(np.asarray, (eligible, ids, probability, proposal, prior))
    n=len(ids)
    if (eligible.shape!=(S,) or eligible.dtype.kind not in 'iu' or np.any(eligible<0) or
            np.any(eligible[1:]<=eligible[:-1]) or prior.shape!=(S,41) or not np.isfinite(prior).all()):
        raise ValueError('invalid receptor prior or ordering')
    valid=ids>=0
    if (ids.shape!=(n,72) or ids.dtype.kind not in 'iu' or (ids< -1).any() or
            (valid.sum(1)<16).any() or not np.isin(ids[valid],eligible).all()):
        raise ValueError('invalid native slate')
    old=np.sort(ids,axis=1)
    if ((old[:,:-1]>=0)&(old[:,1:]==old[:,:-1])).any():
        raise ValueError('duplicate native receptor')
    if probability.shape!=(n,72,3) or probability.dtype.kind!='f' or not np.isfinite(probability).all():
        raise ValueError('expected direct, reported and conditional probabilities')
    if (probability<0.).any() or (probability>1.).any():
        raise ValueError('probability outside the unit interval')
    if (proposal.ndim!=2 or proposal.shape[0]!=n or proposal.shape[1]<WIDTH or
            proposal.dtype.kind not in 'iu' or not np.isin(proposal,eligible).all()):
        raise ValueError('invalid independent graph candidates')
    prop=np.searchsorted(eligible,proposal[:,:WIDTH]).astype('i4')
    if (np.diff(np.sort(prop,axis=1),axis=1)==0).any():
        raise ValueError('duplicate graph candidate')
    direct,tested,signed=np.moveaxis(np.where(valid[:,:,None],probability,0.).astype('f'),2,0)
    contact=tested*signed
    weak=tested-contact
    activity=.5*(direct+contact)
    order=np.argsort(-np.where(valid,activity,-1.),axis=1,kind='stable')
    rank=np.argsort(order,axis=1,kind='stable')
    own=np.searchsorted(eligible,ids)
    own[~valid]=S
    first=take(own,order[:,:16])
    row=np.arange(n)[:,None]
    def dense(values):
        matrix=np.zeros((n,S+1),'f')
        matrix[row,own]=np.where(valid,values,0.)
        matrix[:,S]=0.
        return matrix
    a=dense(activity)
    nom=dense((rank==0).astype('f'))
    belief=dense(tested)
    recv=dense(contact)
    distribution=np.power(a,.83)
    distribution/=distribution.sum(1,keepdims=True).clip(min=1.e-8)
    peer={}
    if routes is not None:
        if routes.n!=n or len(routes.rep)<23 or not set(ROUTES)<=set(routes.groups):
            raise ValueError('invalid submitted routes')
        rep=np.asarray(routes.rep);slot=np.asarray(routes.slot)
        if rep.ndim!=1 or slot.shape!=(n,) or not np.array_equal(slot[rep],np.arange(len(rep))):
            raise ValueError('invalid owner mapping')
        base=(distribution[rep].sum(0,keepdims=True)-distribution[rep[slot]])/(len(rep)-1)
        base=base.clip(min=0.)
        extra=np.zeros_like(a)
        for name in ROUTES:
            adj=routes.groups[name].route
            i,j=adj.nonzero()
            if adj.shape!=(n,n) or not np.isin(j,rep).all() or (slot[i]==slot[j]).any() or not np.isfinite(adj.data).all():
                raise ValueError('invalid owner contacts')
            if (adj.data<0).any():
                raise ValueError('negative affinity')
            weight=adj.sum(1).A1
            if (np.abs(weight-(weight>0.))>.002).any():
                raise ValueError('unnormalised owner route')
            x=adj@distribution
            corrected=x*((.002+x)/(.002+base))**.25
            extra+=.70*corrected+.30*np.sqrt(x*distribution)
            peer[name]=(x,corrected,adj)
        extra+=.003*distribution
        extra[row,first]=-2.;extra[:,S]=-3.
        high=np.argsort(-extra,axis=1,kind='stable')[:,:4]
        first=np.column_stack([first,high])
    missing=(prop[:,:,None]==first[:,None,:]).any(2)
    choices=np.argsort(missing,kind='stable',axis=1)[:,:WIDTH-first.shape[1]]
    panel=np.column_stack([first,take(prop,choices)])
    if (np.diff(np.sort(panel,axis=1),axis=1)==0).any() or (panel>=S).any():
        raise ValueError('ambiguous receptor panel')
    values={}
    def add(key,v):
        values[key]=np.broadcast_to(np.asarray(v,'f'),panel.shape)
    def extended(key,v):
        add(key,v);add(key+'_gap',v-v.max(1,keepdims=True))
        add(key+'_anchor',v-v[:,:1]);add(key+'_top',v.max(1,keepdims=True))
    def point(x):
        return x[row,panel]
    g=np.where(panel[:,:,None]==prop[:,None,:],np.arange(1,WIDTH+1),WIDTH+1).min(2)
    add('graph',g);add('allocation',np.arange(WIDTH)[None,:]);add('retained',np.arange(WIDTH)[None,:]<16)
    add('model',point(dense(valid)))
    add('rank',point(dense(1./(rank+1))))
    for label,v in [('utility',a),('distribution',distribution),('reported',belief),('contact',recv),
                    ('weak',dense(weak)),('response',dense(signed)),('direct',dense(direct))]:
        extended(label,point(v))
        add(label+'_mass',v.sum(1,keepdims=True))
    add('disagreement',point(dense(direct-contact)))
    add('odds',point(a)/(.01+point(belief-recv)))
    add('peak_mass',np.square(distribution).sum(1,keepdims=True))
    if routes is not None:
        add('prior',point(base))
        for name,(x,c,adj) in peer.items():
            tag=name+'_'
            for kind,m in [('active',a),('measured',belief),('conditional_mass',recv),('winner',nom)]:
                received=point(adj@m)
                add(tag+kind,received)
                add(tag+kind+'_gap',received-received.max(1,keepdims=True))
            extended(tag+'vote',point(x));extended(tag+'adjusted',point(c))
            add(tag+'agreement',np.sqrt(point(distribution)*point(x)))
            add(tag+'penalty',np.log((.002+point(x))/(.002+point(base))))
            add(tag+'uncertainty',values[tag+'measured']-values[tag+'conditional_mass'])
            add(tag+'selectivity',(values[tag+'conditional_mass']+.001)/(.002+values[tag+'measured']))
            add(tag+'degree',np.diff(adj.indptr)[:,None])
            add(tag+'concentration',adj.power(2).sum(1).A1[:,None])
    for j in range(41):
        add('history_'+str(j),prior[panel,j])
    fields=np.stack(list(values.values()),axis=2).astype('f2')
    if not np.isfinite(fields).all():
        raise ValueError('nonfinite calibration fields')
    return NS(ids=eligible[panel],values=fields,names=list(values))
def predict(panel,models,feature_names,threads=1):
    if panel.names!=list(feature_names) or threads<1 or threads>64:
        raise ValueError('feature or CPU configuration mismatch')
    n,m=panel.ids.shape
    x=panel.values.reshape(n*m,-1).astype('f')
    result={}
    for name,model in models.items():
        if model.num_feature()!=x.shape[1]:
            raise ValueError('unexpected model width')
        raw=model.predict(x,raw_score=True,num_threads=threads).reshape(n,m)
        if not np.isfinite(raw).all():
            raise ValueError('invalid score')
        result[name]=raw.astype('f')
    return result
def reorder(order,panel,score,*,weight,lock=1,enabled=None):
    entry=np.asarray(order)
    scores=np.asarray(score)
    ids=np.asarray(panel)
    n=len(entry)
    if entry.shape!=(n,10) or ids.shape!=(n,WIDTH) or scores.shape!=ids.shape:
        raise ValueError('invalid panel shape')
    for v in (entry,ids):
        if v.dtype.kind not in 'iu' or (v<0).any() or (np.diff(np.sort(v,axis=1),axis=1)==0).any():
            raise ValueError('not a valid receptor order')
    if not np.isfinite(scores).all() or not np.isfinite(weight) or weight<0. or lock not in range(1,10):
        raise ValueError('invalid scoring parameters')
    if enabled is None:
        active=np.ones(n,bool)
    else:
        active=np.asarray(enabled)
        if active.shape!=(n,) or active.dtype.kind!='b':
            raise ValueError('invalid acceptance mask')
    valid=entry[:,:,None]==ids[:,None,:]
    known=valid.any(2)&active[:,None]
    supported=known[:,lock:]
    value=take(scores,valid.argmax(2))*weight-np.log1p(np.arange(10))[None,:]
    sequence=np.argsort(-np.where(supported,value[:,lock:],-np.inf),axis=1,kind='stable')+lock
    select=take(sequence,(supported.cumsum(1)-1).clip(min=0))
    out=entry.copy()
    out[:,lock:]=np.where(supported,take(entry,select),entry[:,lock:])
    return out
