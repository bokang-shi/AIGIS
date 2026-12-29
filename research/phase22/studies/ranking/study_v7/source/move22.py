"""Single target moves. A guarded move can reorder an incumbent or admit a new identity."""
from panel22 import *
from types import SimpleNamespace as NS
from scipy.special import expit
def move(src,target,position,enabled):
    """Move forward only. Preserve the remaining incumbent order exactly."""
    m,k=src.shape
    assert k==K
    current=np.min(np.where(src==target[:,None],np.arange(k),k),1)
    valid=enabled&(current>position)&(position>=0)&(position<k)
    loc=np.broadcast_to(np.arange(k),(m,k)).copy()
    loc-=(loc>position[:,None])&(loc<=current[:,None])&valid[:,None]
    out=take(src,loc)
    v=np.flatnonzero(valid);out[v,position[v]]=target[v]
    return out
def reverse(ids,pick,values=None,default=0):
    """Align a sparse list to a second list including absent values."""
    q=np.arange(len(ids))[:,None]
    if values is None:
        values=np.arange(1,ids.shape[1]+1,dtype='i2')[None,:]
    offset=np.full((len(ids),P+1),default,dtype=values.dtype)
    offset[q,ids]=values
    offset[:,P]=default
    return offset[q,pick]
def score_mix(spec,head):
    r=d=a=c=0.
    for m,(name,e,w) in enumerate(spec):
        ids,z=neural(name,e)
        if m==0:
            bank=ids;score=np.zeros_like(z[:,:,head]);square=np.zeros_like(z[:,:,head,0]);qsign=np.zeros_like(square)
        else:eq(bank,ids)
        s=z[:,:,head].astype('f')
        er,ec,ed=np.moveaxis(s,-1,0)
        prob=hazard(er)+hazard(ec)
        sel=.45*ed+.55*prob
        score+=w*s
        square+=w*sel**2
        qsign+=w*sel
        a+=w
    r,c,d=np.moveaxis(score/a,-1,0)
    std=np.sqrt(np.maximum(0.,square/a-(qsign/a)**2))
    logp=hazard(r)+hazard(c);value=qsign/a
    return dict(ids=bank,value=value,report=r,direct=d,sign=c,logp=logp,noise=std,
        preference=hazard(r)+2.*hazard(c),prob=expit(r)*expit(c))
def one_actor(src,ids,score,kind='outside'):
    # Rank by one withheld score conditional on the incumbent menu.
    invalid=ids==P
    rank=reverse(src,ids,default=K+1)
    if kind=='outside':invalid|=rank<=K
    elif kind=='inside':invalid|=(rank>K)|(rank==1)
    elif kind=='front':invalid|=rank==1
    elif kind=='secondary':invalid|=rank<=3
    else:raise KeyError(kind)
    selected=(np.where(invalid,-np.inf,score)).argmax(1)
    q=np.arange(len(src));target=ids[q,selected]
    valid=~invalid[q,selected]
    return NS(candidate=target,ok=valid,col=selected,rank=rank[q,selected],source=src)
def margins(actor,ids,signal,default=-40.):
    x=reverse(ids,actor.source,signal,default)
    u=signal[np.arange(len(ids)),actor.col];return u[:,None]-x
def evidence(actor,msg):
    ids=msg['ids'];q=np.arange(len(ids))
    loc=reverse(ids,actor.source)
    z={}
    for key,s in msg.items():
        if key=='ids':continue
        x=s[q,actor.col]
        base=take(s,(loc-1).clip(min=0));default=-30. if key not in ('noise','prob','sign')else 0.
        base=np.where(loc>0,base,default)
        z[key]=x
        z['vs_'+key]=x[:,None]-base
    return z
def summary(h,key,src,v):
    eq(src,h.starts[key][:N])
    q=np.arange(N)
    r=h.flags(v,q);z=h.ref[key]
    out={k:x.astype('f8')-z[k][:N]for k,x in r.items()}
    return NS(maps=out['map10'],a1=out['a1'],w1=out['w1'],a10=out['a10'],w10=out['w10'],choice=out['choice'],change=np.any(src!=v,1))
def subset(out,selection):
    ok=selection&out.change
    return tuple([int(ok.sum()),round(float(out.maps[ok].sum()),2),int(out.a1[ok].sum()),int(out.w1[ok].sum()),int(out.a10[ok].sum()),int(out.w10[ok].sum()),round(float(out.choice[ok].sum()),1)])
def investigate(h,key,msg,name):
    src=h.starts[key][:N];rows=[]
    for kind,slot in [('outside',10),('outside',5),('inside',1),('front',1)]:
        act=one_actor(src,msg['ids'],msg['value'],kind)
        good=act.ok&h.roster['safe']
        z=evidence(act,msg)
        pos=np.full(len(src),slot-1)
        alt=move(src,act.candidate,pos,good)
        dated=summary(h,key,src,alt)
        win=dated.maps>0
        tag=f'{key}.{kind}.{slot}'
        print(name,tag,'total',*subset(dated,good),'up',*subset(dated,win)[:2],flush=True)
        for criterion,series in [('relative',z['vs_value'][:,slot-1]),('lead',z['vs_value'][:,0]),('absolute',z['value']),('sign',z['sign']),('response',z['vs_preference'][:,slot-1]),('certainty',z['value']-z['noise'])]:
            for quant in [.0,.5,.75,.9,.95,.975,.99]:
                gate=np.quantile(series[good],quant);sel=good&(series>=gate)
                stats=subset(dated,sel)
                rows.append(dict(label=tag,criterion=criterion,q=quant,limit=float(gate),stats=stats))
        for row in sorted([r for r in rows if r['label']==tag],key=lambda a:-a['stats'][1])[:1]:
            print('  best',row['criterion'],row['q'],*row['stats'])
    report(OUT/'actors'/f'{key}_{name}.json',rows)
SPECS=dict(base=[('union',4,1),('relation_off',4,2),('high',4,1),('pair',4,1)],winner=[('relation_off',4,1)],
          mature=[('union',14,1),('relation_off',14,2),('high',14,1),('pair',14,1)])
if __name__=='__main__':
    h=Audit()
    for name in sys.argv[1:]:
        for j,t in enumerate(('ind','joint')):
            msg=score_mix(SPECS[name],j)
            investigate(h,t,msg,name)
            del msg;gc.collect()
