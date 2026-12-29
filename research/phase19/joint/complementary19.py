"""Vote on an existing order using peers that never saw the receiving alias."""
import hashlib
from types import SimpleNamespace as NS
import numpy as np
from library_graph19 import canonical
from library_direct19 import slots,take
from pair_credible19 import prior
from joint_partitions19 import advance

VIEWS=('opposite','same','before','same_before','molecular','ordinary',
       'unshared','shared','random','truncated','paired','paired_same')
def speakers(x,fp,raw,neutral,eligible):
    n=len(fp)
    # In rare ties on all molecular fields, choose the same speaker even
    # if multiple score packets contain different boundary predictions.
    packet=np.column_stack((x['primary'],x['soft'],x['partition'],x['split_support'].T,
            x['split_soft'].transpose(1,0,2).reshape(n,-1),x['split_pre'].transpose(1,0,2).reshape(n,-1)))
    stamp=np.array([hashlib.sha256(row).digest()for row in packet.astype('<i2')],'V32')
    perm=np.argsort(stamp,kind='stable')
    g,allow,rep=canonical(raw[perm],neutral[perm],fp[perm],eligible[perm])
    rev=np.argsort(perm)
    return g[rev],allow[rev],perm[rep]

def pairs(fp,rep,group,use,block=172):
    """All distinct valid radius peers, no candidate-specific topology."""
    if len(rep)<2:return
    base=np.unpackbits(fp[:,0],axis=1).astype('f')
    mass=base.sum(1);targets=base[rep].T.copy()
    ix=np.flatnonzero(use)
    for lo in range(0,len(ix),block):
        row=ix[lo:lo+block]
        inter=base[row]@targets
        den=mass[row,None]+mass[rep][None,:]-inter
        r,c=np.nonzero((5*inter>=2*den)&(den>0)&(group[row,None]!=group[rep][None,:]))
        yield row[r],rep[c]

def rankfield(order,columns):
    v=np.full((len(order),columns),11,'i1')
    v[np.arange(len(order))[:,None],order]=np.arange(1,11)
    return v

def votes(x,fp,raw,neutral,safe,start,native,sign,*,depth=4,axis=2637):
    if depth not in (2,3,4):raise ValueError('only short head challenges')
    n=len(start)
    if start.shape!=(n,10)or native.shape!=(n,72)or sign.shape!=native.shape:raise ValueError('prediction shape')
    g,eligible,rep=speakers(x,fp,raw,neutral,safe)
    use=x['support']
    p=x['partition']
    if (use&~eligible).any() or (p[~eligible]>=0).any():raise ValueError('blocked recipient')
    a,b=np.triu_indices(depth,1)
    current=start[:,:depth]
    slot=slots(native,current)-1
    valid=slot<72
    margin=np.where(valid,take(sign,slot.clip(0,71)),0.).astype('f8')
    if not np.isfinite(margin).all():raise ValueError('nonfinite scores')
    # Arrays over rank addresses only. Non-nominations are encoded as 11.
    split=[rankfield(row,axis) for row in x['split_soft']]
    before=[rankfield(row,axis) for row in x['split_pre']]
    full=rankfield(x['soft'],axis);solo=rankfield(x['primary'],axis)
    terms={k:np.zeros((n,len(a),2),'f8')for k in VIEWS}
    blinded=np.array([1. if hashlib.sha256(b'opposition:'+f.tobytes()).digest()[0]%2 else -1. for f in fp],'f4')
    E=len(a);stats=np.zeros((n,3),'i4')
    def sign_vote(field,j,targets):
        v=field[j[:,None],targets]
        return np.sign(v[:,a]-v[:,b]),(v[:,a]<=10)&(v[:,b]<=10)
    for row,peer in pairs(fp,rep,g,use):
        for lo in range(0,len(row),32768):
            i=row[lo:lo+32768];j=peer[lo:lo+32768]
            contrast=p[i]!=p[j]
            enabled=x['split_support'][:,j].T
            opposite=enabled&contrast
            same=enabled&~contrast
            joint=opposite.any(1)&same.any(1)
            if (p[i]<0).any()or (p[j]<0).any():raise ValueError('invalid half')
            for k,what in enumerate((np.ones(len(i)),opposite.any(1),joint)):
                stats[:,k]+=np.bincount(i,weights=what,minlength=n).astype('i4')
            index=i[:,None]*E+np.arange(E)
            target=current[i]
            def add(k,v,m):
                for idx,val in enumerate((m,np.where(m,v,0.))):
                    terms[k][:,:,idx]+=np.bincount(index.ravel(),weights=val.ravel(),minlength=n*E).reshape(n,E)
            for k,field in [('ordinary',full),('molecular',solo)]:
                v,m=sign_vote(field,j,target)
                add(k,v,m&joint[:,None])
            for family,head in [(split,'opposite'),(before,'before')]:
                state=np.zeros((2,len(i),E,2),'f4')
                hidden=np.zeros_like(state[0])
                for c,field in enumerate(family):
                    v,m=sign_vote(field,j,target)
                    for k,z in enumerate((opposite,same)):
                        keep=z[:,c,None]&m
                        state[k,:,:,0]+=keep
                        state[k,:,:,1]+=np.where(keep,v,0)
                    if head=='opposite':
                        available=opposite[:,c,None]&(m|(v!=0))
                        hidden[:,:,0]+=available
                        hidden[:,:,1]+=np.where(available,v,0)
                count=state[:,:,:,0]
                rate=state[:,:,:,1]/np.maximum(count,1.)
                show=(count>0)&joint[None,:,None]
                add(head,rate[0],show[0])
                add('same'if head=='opposite'else'same_before',rate[1],show[1])
                if head=='opposite':
                    add('paired',rate[0],show[0]&show[1])
                    add('paired_same',rate[1],show[0]&show[1])
                    add('unshared',rate[0],count[0]>0)
                    add('shared',rate[1],count[1]>0)
                    add('random',rate[0]*blinded[j,None],show[0])
                    add('truncated',hidden[:,:,1]/np.maximum(hidden[:,:,0],1.),(hidden[:,:,0]>0)&joint[:,None])
    for key,v in terms.items():
        if not (np.abs(v[:,:,1])<=v[:,:,0]+1.e-6).all():raise ValueError('vote overflow')
    np.testing.assert_array_equal(terms['paired'][:,:,0],terms['paired_same'][:,:,0])
    return NS(a=a,b=b,terms=terms,stats=stats,valid=valid[:,a]&valid[:,b]&use[:,None],
          margin=margin[:,a]-margin[:,b],independent=slots(x['primary'],current),n=n)

def decide(start,field,source='opposite',*,mode='standard',depth=2):
    a,b=field.a,field.b
    vote=field.terms[source]
    def strength(v):
        return v[:,:,1]/np.sqrt(v[:,:,0].clip(1))
    evidence=strength(vote)
    threshold=1.645+prior(field.margin)
    allowed=(vote[:,:,0]>=3)&field.valid&(b<depth)
    if mode=='reversed':evidence=-evidence
    elif mode=='confirm':allowed&=strength(field.terms['same'])>1.645
    elif mode=='independent':
        pos=field.independent
        allowed&=pos[:,b]<pos[:,a]
    elif mode=='signed':allowed&=field.margin<=0.
    elif mode=='contrast':evidence-=np.maximum(0.,strength(field.terms['molecular']))
    elif mode=='unweighted':threshold=1.645
    elif mode!='standard':raise ValueError('unsupported comparison')
    accept=allowed&(evidence>threshold)
    permit=np.zeros((len(start),depth,depth),bool)
    keep=b<depth
    permit[:,a[keep],b[keep]]=accept[:,keep]
    out=advance(start,permit,limit=depth)
    np.testing.assert_array_equal(out[field.stats[:,0]==0],start[field.stats[:,0]==0])
    np.testing.assert_array_equal(np.sort(start),np.sort(out))
    np.testing.assert_array_equal(start[:,depth:],out[:,depth:])
    return out

def menus(start,field):
    v={k:decide(start,field,k)for k in VIEWS}
    for k in ('reversed','confirm','independent','signed','contrast','unweighted'):
        v[k]=decide(start,field,mode=k)
    for key in ('opposite','paired','same','molecular'):
        v[key+'_four']=decide(start,field,key,depth=4)
    return v
