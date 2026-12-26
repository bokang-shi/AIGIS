"""Opt-in supplied-library ranking on top of the frozen 2024-updated Joint Prediction.

Import *after* the original portable_graph18 and the verified identity module.
No row addresses, documents, outcomes, training apparatus or file outputs.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
import portable_graph18 as parent
from chemical_ballot import select,split_keys,SALTS,counts
from joint_roles import preserve,combine
METHODS=('fixed_diverse','digest_mean','thin_diverse','fixed_center','thin_center')
BASE='6e9b1dec83fc49e84132741b6910128c808523d4e9c593e34c9cd4b118b3f318'
SIG='1a301bb530f50a0223eb137d44752e233d4fb3cc696be62d63b38da549f6379c'
net=parent.net;rules=parent.rules;fusion=parent.fuse
def need(b,reason):
    if not b:raise ValueError(reason)
def register(fp,conn,neutral,token):
    s=np.argsort(token,kind='stable')
    rep,grp,_=parent.identity.canonical(fp[s],np.asarray(conn)[s],np.asarray(neutral)[s])
    own=np.zeros_like(grp);own[s]=grp
    return s[rep],own
@torch.inference_mode()
def wide(fp,rep,own,device='cpu',batch=96):
    """Top 120 in the released discrete order. Discard non-voting edges only after ranking."""
    n=len(fp);m=len(rep);k=min(120,m-1)
    ids=np.full((n,120),-1,'i4');e=np.zeros((n,120,2),'f')
    if k<=0:return ids,e
    dtype=torch.float16 if device=='cuda' else torch.float32
    # Store one byte per bit on CPU. Materialize only a single view of the bank in float.
    bank=torch.as_tensor(np.unpackbits(fp[rep].transpose(1,0,2).copy(),axis=2),device=device)
    sizes=bank.sum(2,dtype=torch.float32)
    for start in range(0,n,batch):
        sl=slice(start,start+batch)
        q=torch.as_tensor(np.unpackbits(fp[sl],axis=2),device=device,dtype=dtype)
        counts=q.sum(2,dtype=torch.float32)
        for j,w in enumerate((.36,.18,.18,.14,.14)):
            hit=(q[:,j]@bank[j].to(dtype).T).float()
            score=hit/(counts[:,j,None]+sizes[j][None,:]-hit).clamp_min(1.)
            if j==0:circ=score;mean=w*score
            else:mean.add_(score,alpha=w)
            del score,hit
        ranking=.42*circ+.58*mean
        ranking[torch.arange(len(q),device=device),torch.as_tensor(own[sl],device=device,dtype=torch.long)]=-1.
        # Use exact nonnegative float ordering with an explicit canonical
        # secondary key. Equivalent to stable descending sort, bounded memory.
        bits=ranking.contiguous().view(torch.int32).long()
        key=bits*(m+1)-torch.arange(m,device=device)
        top=torch.topk(key,k,dim=1,sorted=True).indices
        sim=torch.stack([circ.gather(1,top),mean.gather(1,top)],2).cpu().numpy()
        active=sim[:,:,0]>.33
        ids[sl,:k]=np.where(active,rep[top.cpu().numpy()],-1)
        e[sl,:k]=np.where(active[:,:,None],sim,0.)
        del key,bits,top,ranking,circ,mean
    need(((own[ids]!=own[:,None])|(ids<0)).all(),'Self-alias')
    del bank,sizes
    fixed=ballot_edges(fp,ids)
    need(np.abs(fixed-e).max()<=2.e-7,'Unexpected geometry discrepancy')
    return ids,fixed
def ballot_edges(fp,peers):
    """Score selected edges from packed intersections on CPU in a fixed-width layout.

    This controls ulp drift from unrelated bank sizes in the weighted five-view sum.
    Distinct-identity selection stays exactly as in the released discrete graph.
    """
    areas=counts(fp)
    out=np.zeros((*peers.shape,2),'f')
    for start in range(0,len(fp),480):
        sl=slice(start,start+480)
        j=np.maximum(peers[sl],0)
        intersections=counts(fp[sl,None]&fp[j])
        sim=torch.from_numpy(intersections)/torch.from_numpy(areas[sl,None]+areas[j]-intersections).clamp_min(1)
        blend=sim[:,:,0]*.36
        for k,w in enumerate((.18,.18,.14,.14),1):blend.add_(sim[:,:,k],alpha=w)
        out[sl]=np.stack((sim[:,:,0].numpy(),blend.numpy()),axis=2)
    out[peers<0]=0.
    return out
def partitions(fp,conn,neutral,token,rep,own,salt,device):
    bucket=split_keys(fp[rep],salt)[own]
    p=np.full((len(fp),12),-1,'i4');e=np.zeros((len(fp),12,2),'f')
    for key in range(10):
        at=np.flatnonzero(bucket==key)
        if not len(at):continue
        q,s=parent.graph(fp[at],np.asarray(conn)[at],np.asarray(neutral)[at],token[at],device)
        valid=(q>=0)&(s[:,:,0]>.33)
        sort=np.argsort(~valid,axis=1,kind='stable')
        p[at]=np.take_along_axis(np.where(valid,at[q],-1),sort,axis=1)
        e[at]=np.take_along_axis(np.where(valid[:,:,None],s,0.),sort[:,:,None],axis=1)
    need(((own[p]!=own[:,None])|(p<0)).all(),'Self-alias')
    fixed=ballot_edges(fp,p)
    need(np.abs(fixed-e).max()<=2.e-7,'Unexpected geometry discrepancy')
    return p,fixed
def geometry(packed,views,ids,conn,neutral,methods,device):
    need(len(packed)>0 and packed.shape==(len(ids),5,256) and packed.dtype==np.uint8,'Malformed chemistry')
    need(views.shape==(len(ids),5,10) and ids.shape==(len(ids),18),'Misaligned chemical proposals')
    need(methods and set(methods)<=set(METHODS) and len(set(methods))==len(methods),'Unsupported or repeated strategy')
    token=parent.tokens(views.astype('<i2'),ids.astype('<i2'))
    rep,own=register(packed,conn,neutral,token)
    results={}
    if any(k!='digest_mean' for k in methods):
        x,e=wide(packed,rep,own,device)
        for k in methods:
            if k!='digest_mean':results[k]=select(packed,x,e,k)
    if 'digest_mean' in methods:
        for salt in SALTS:
            results['digest_'+str(salt)]=partitions(packed,conn,neutral,token,rep,own,salt,device)
    return results
@torch.inference_mode()
def group(models,device,known,base,veto,ids,features,prior,peers,edge):
    state=net.attach(ids,peers,edge,known,device,chunk=128)
    valid=(~veto)&state.active.any(1).cpu().numpy()
    pool=state.t.cpu().numpy().astype('i2')
    data=torch.as_tensor(features,device=device,dtype=torch.float32)
    need(data.shape==(len(ids),18,63) and len(models)==3,'Unknown calibrated graph')
    post=[]
    for model in models:
        vec=[]
        for i in torch.arange(len(ids),device=device).split(128):
            val,mask=model(data,state,i)
            vec.append(torch.sigmoid(val).masked_fill(~mask[:,:,None],0.))
        post.append(torch.cat(vec).cpu().numpy())
    scores=np.mean(post,axis=0)
    need(np.isfinite(scores).all(),'Invalid floating point model output')
    picks=rules.proposals(base,known,pool,valid,scores,prior)['free']
    votes=fusion.corroboration(ids,peers,edge,known,picks)
    proposed=fusion.compose(base,base,known,picks,votes,valid)
    return NS(orders={k:proposed[k] for k in ('consensus','tail')},votes=votes,picks=picks,
        linked=valid,peers=peers,edge=edge,selected=pool)
def finish(original,known,variants,methods):
    orders=dict(original.orders)
    for strategy in methods:
        for kind in ('consensus','tail'):
            if strategy=='digest_mean':
                alt=combine([variants['digest_'+str(h)].orders[kind] for h in SALTS],known)
            else:alt=variants[strategy].orders[kind]
            first=original.orders[kind]
            fixed=preserve(first,alt,known,5 if kind=='tail' else 0)
            need(np.array_equal(fixed[~known[first]],first[~known[first]]),'Unfamiliar rank changed')
            need(np.array_equal(fixed[original.veto],original.orders['independent'][original.veto]),'Veto bypassed')
            if kind=='tail':need(np.array_equal(fixed[:,:5],original.orders['independent'][:,:5]),'Front changed')
            orders[strategy+'_'+kind]=fixed
    return NS(parent=original,orders=orders,graphs=variants,strategies=tuple(methods),known=known)
class _History:
    def __init__(self,service):
        self.service=service
    def __getattr__(self,k):
        return getattr(self.service,k)
    def rerank(self,current,view,t,x,s,packed):
        out=self.service.rerank(current,view,t,x,s,packed)
        self.x=x;self.record=s['record'];self.values=out[1]['early']
        return out
@torch.inference_mode()
def expand(engine,service,views,packed,conn,neutral,methods=('fixed_diverse',)):
    """One original release call plus only the extra chemistry graphs selected by the caller."""
    need(__debug__ and parent.sha(Path(parent.__file__))==BASE,'Unrecognised parent')
    need(isinstance(engine,parent.Consensus) and engine.info['modules']==parent.specification(),'Unknown graph engine')
    need(engine.info['code']==BASE and engine.info['features']==63,'Frozen graph changed')
    trace=_History(service)
    z=engine.apply(trace,views,packed,conn,neutral)
    known=engine.adapter.known;device=engine.device
    prior=np.stack([trace.record,*[trace.values[k] for k in ('active','response','weak')]],axis=2).astype('f')
    features=net.inputs(z.ids,views,known,trace.x,trace.cache['earlier'],trace.cache['recent'])
    packets=geometry(packed,views,z.ids,conn,neutral,methods,device)
    variants={k:group(engine.models,device,known,z.orders['independent'],z.veto,z.ids,features,prior,p,e) for k,(p,e) in packets.items()}
    return finish(z,known,variants,methods)
def vote_detail(result,i,target):
    """Report each graph's own votes. Do not attribute the secondary order to primary voters."""
    output={}
    for name,z in [('ordinary',result.parent),*result.graphs.items()]:
        index=np.flatnonzero(z.picks[i]==target)
        output[name]=dict(eligible=bool(z.linked[i]),eligible_edges=int(((z.peers[i]>=0)&(z.edge[i,:,0]>.33)).sum()),
            gated_position=int(index[0])+1 if len(index) else None,ballots=int(z.votes[i,index[0]]) if len(index) else None)
    return output
