"""Matched molecular evidence for local reversals and missing relatives.

For every nominated leader, compare each challenger on historical molecules
that were tested on both. Exposures on different molecules are never paired.
Report, potency and signed directions remain separate. The scalar context
contains no assay relation or receptor name inferred from a query outcome.
"""
from proof22 import *
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
from transfer_basis22 import LIGAND
BOX=OUT/'specificity'
def population(scope):
    z=dated();blocked=episodes()[scope];keep=~blocked[z.i]
    levels=np.bincount(z.i[keep],minlength=len(blocked))
    mask=keep&(levels[z.i]>1);u=np.flatnonzero(mask)
    members=np.flatnonzero(levels>1)
    ref=np.load(check(ROOT/'phase16_2026-12-20/core/molecular/packed.npy',LIGAND),mmap_mode='r')
    index=read(check(EARLY/'series/series_wide.npz',WIDE),'broad_index')['broad_index']
    fp=ref[index[z.representative[members]]]
    g=read(check(DEV,PACK),'packed')['packed']
    assert fp.shape==(len(members),5,256)and g.shape==(N,5,256)
    a=np.searchsorted(members,z.i[u]).astype('i4')
    count=levels[members].astype('i4')
    ptr=count.cumsum()-count
    eq(a,np.repeat(np.arange(len(count)),count))
    return NS(fp=fp,q=g,a=a,count=count,ptr=ptr,members=members,eligible=u,
        **{k:getattr(z,k)[u]for k in ['label','target','px','doc','source','year','e']})
def pairs(d,anchor):
    active=np.flatnonzero(d.target==anchor)
    pivot=d.a[active];n=d.count[pivot]
    src=np.repeat(np.arange(len(pivot)),n)
    where=d.ptr[pivot[src]]+np.arange(len(src))-(n.cumsum()-n)[src]
    alt=d.target[where];idx=np.flatnonzero(alt!=anchor)
    # Stable grouping inside a target also makes paper-balanced analyses possible.
    idx=idx[np.lexsort((d.doc[where[idx]],alt[idx]))]
    anchoridx=active[src[idx]];b=where[idx];dst=alt[idx]
    subset,loc,num=np.unique(dst,return_index=True,return_counts=True)
    eligible=num>=3;valid=np.repeat(eligible,num)
    src=src[idx][valid];u=anchoridx[valid];v=b[valid]
    count=num[eligible];offset=count.cumsum()-count
    assert (d.a[u]==d.a[v]).all() and (d.target[u]!=d.target[v]).all()
    same=(d.doc[u]==d.doc[v])&(d.e[u]==d.e[v])&(d.source[u]==d.source[v])
    exact=same&np.isfinite(d.px[u])&np.isfinite(d.px[v])
    potency=np.where(exact,d.px[v]-d.px[u],0.).clip(-4.,4.).astype('f')
    ax=d.label[u]>0;bx=d.label[v]>0
    win=bx&~ax;loss=ax&~bx
    diff=win.astype('f')-loss.astype('f')
    first=np.flatnonzero(np.r_[True,(d.doc[v][1:]!=d.doc[v][:-1])|(d.target[v][1:]!=d.target[v][:-1])])
    if len(u):
        docs=np.diff(np.r_[first,len(v)])
        inv=np.repeat(1./docs,docs).astype('f')
    else:inv=np.empty(0,'f')
    support=np.zeros(len(v),'f') if not len(v) else inv
    return NS(fp=d.fp[pivot],lig=src,target=subset[eligible],n=count,offset=offset,delta=diff,docs=support,
       wins=win,losses=loss,active=bx,both=ax&bx,matched=same,quant=exact,gap=potency,
       recent=np.exp(np.clip((d.year[v].astype('f')-2023.)*.18,-5.,0.)))
def similarity(fp,probe):
    # Tanimoto in five independent packed views.
    total=np.bitwise_count(fp).sum(2,dtype='i2')
    size=np.bitwise_count(probe).sum(2,dtype='i2')
    out=np.empty((len(probe),len(fp),5),'f')
    stride=max(1,17800//len(fp))
    for j in range(0,len(probe),stride):
        section=slice(j,j+stride)
        u=np.bitwise_count(probe[section,None]&fp[None]).sum(3,dtype='i2')
        out[section]=u.astype('f')/np.maximum(total[None]+size[section,None]-u,1)
    return out
def compute(d,anchor,query):
    r=pairs(d,anchor)
    if not len(r.target):return None
    def sum1(y):return np.add.reduceat(y,r.offset,axis=-1)
    def maximum(y):return np.maximum.reduceat(y,r.offset,axis=-1)
    initial=dict(observations=r.n,papers=sum1(r.docs),wins=sum1(r.wins),losses=sum1(r.losses),both=sum1(r.both),
              active=sum1(r.active),matched=sum1(r.matched),exact=sum1(r.quant),
              quantitative_shift=sum1(r.gap)/(2.+sum1(r.quant)),
              sign_shift=sum1(r.delta)/(2.+sum1(np.abs(r.delta))),
              paper_shift=sum1(r.delta*r.docs)/(1.+sum1(np.abs(r.delta)*r.docs)),
              matched_shift=sum1(r.matched*r.delta)/(2.+sum1(r.matched*np.abs(r.delta))))
    blocks=[]
    chunk=min(192,max(1,440000//len(r.lig)))
    for start in range(0,len(query),chunk):
        q=query[start:start+chunk]
        sim=similarity(r.fp,d.q[q])
        avg=sim.mean(2);morgan=sim[:,:,0]
        sharp=np.sqrt(sim.min(2)*sim.max(2))
        weight=.45*avg+.25*morgan+.30*sharp
        peak=weight[:,r.lig]
        dense=avg[:,r.lig]
        values={k:np.broadcast_to(v,(len(q),len(r.target)))for k,v in initial.items()}
        values.update(closest=maximum(peak),closest_active=maximum(peak*r.active),
             closest_win=maximum(peak*r.wins),closest_loss=maximum(peak*r.losses),
             closest_both=maximum(peak*r.both),closest_favoured=maximum(peak*(r.gap>=.5)),
             closest_opposed=maximum(peak*(r.gap<=-.5)),best_morgan=maximum(morgan[:,r.lig]))
        for kind,coefficient,mod in [('local',20,1.),('paper',13,r.docs),('near',30,r.matched),
                 ('era',12,r.recent),('average',12,1.)]:
            proxy=dense if kind=='average' else peak
            scale=np.exp(coefficient*(proxy-.8))*mod
            total=sum1(scale);record=sum1(r.quant*scale)
            vote=sum1(r.delta*scale);discord=sum1(np.abs(r.delta)*scale)
            activity=sum1(r.active*scale)
            strength=sum1(r.gap*scale)
            support=total.clip(1.e-12)
            direction=vote/discord.clip(1.e-12)
            count=total*total/sum1(scale**2).clip(1.e-23)
            output=dict(moment=vote/support,preference=direction,coverage=activity/support,power=count,
                    potency=strength/record.clip(1.e-12),matched=record/support)
            if kind in ('local','paper'):
                output.update(signal=vote*vote/((discord**2).clip(1.e-23)),
                   select=vote/np.sqrt(sum1(scale**2*np.abs(r.delta)).clip(1.e-23)),
                   activity=(activity+.25*maximum(scale))/(support+.5*maximum(scale)))
            values.update({kind+'_'+k:v for k,v in output.items()})
        z=np.stack(list(values.values()),2)
        assert np.isfinite(z).all()
        blocks.append(z.astype('f2'))
    return query,anchor,r.target,np.concatenate(blocks),list(values)
def prepare(scope,threads):
    tic=time.time();record=population(scope)
    z=starts()
    p=OUT/'certification/companions.npz'
    chosen=read(check(p,file(p.with_suffix('.json'))['predictions']),scope+'_ind_combined__together',
          scope+'_joint_endorsement__together')
    q=np.arange(N)
    labels=[z['ind'][:N],z['joint'][:N],*chosen.values()]
    matrix=np.column_stack([v[:,0]for v in labels])
    valid=roster()['safe']
    requests={int(a):np.flatnonzero(np.any(matrix==a,1)&valid)for a in np.unique(matrix[valid])}
    targets=sorted(requests,key=lambda a:-len(requests[a]))
    keys=[];out=[];info={};order={}
    def run(a):return compute(record,a,requests[a])
    chunks=24
    with ThreadPoolExecutor(max_workers=threads)as pool:
        for i,m in enumerate(np.array_split(np.array(targets,'i4'),chunks)):
            path=BOX/scope/f's{i:02}.npz';meta=path.with_suffix('.json')
            plans={str(a):sig(requests[a])for a in m}
            if meta.exists():
                r=file(meta);assert r['source']==sha(Path(__file__)) and r['plan']==plans
                check(path,r['block']);info[path.name]=r['block'];order.update(r['mapping']);keys=r['columns'];continue
            rows=[];holder={};offset=0
            for result in pool.map(run,m):
                if result is None:continue
                samples,anchor,receiver,y,fields=result
                if not keys:keys=fields
                assert keys==fields and int(anchor)not in order
                record0=dict(first=offset,n=len(samples),m=len(receiver))
                order[str(anchor)]=record0;holder[str(anchor)]=record0
                rows.append(dict(sample=np.repeat(samples,len(receiver)).astype('i4'),
                      leader=np.full(len(samples)*len(receiver),anchor,'i2'),
                      receiver=np.tile(receiver,len(samples)).astype('i2'),
                      features=y.reshape(-1,len(keys))))
                offset+=len(samples)*len(receiver)
            if not rows:continue
            z={k:np.concatenate([part[k]for part in rows])for k in rows[0]}
            npz(path,**z)
            info[path.name]=sha(path)
            report(meta,dict(source=sha(Path(__file__)),plan=plans,columns=keys,mapping=holder,block=info[path.name]))
            log('block',scope,i,len(z['sample']),round(path.stat().st_size/1048576,2),round(time.time()-tic,2))
    path=BOX/scope/'index.json'
    report(path,dict(source=sha(Path(__file__)),probes=PACK,structure=LIGAND,history=EPISODES,
        guard=sha(OUT/'identity/eligibility.json'),times=sha(HERE/'proof22.py'),
        scope=scope,requests=sum(map(len,requests.values())),rows=len(record.members),
        blocks=info,columns=keys,forecasts=sha(p)))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('scope',choices=['disjoint','series'])
    p.add_argument('--threads',type=int,default=3)
    c=p.parse_args()
    prepare(c.scope,c.threads)
