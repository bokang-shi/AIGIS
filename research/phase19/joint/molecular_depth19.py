"""Independent speaker decisions, applied to a Joint top ten without changing its members."""
from types import SimpleNamespace as NS
import numpy as np
from library_direct19 import slots,take
from joint_partitions19 import advance
from pair_credible19 import prior
import complementary19 as pair

def panel(x,fp,raw,neutral,safe,reference,native,conditional,*,extra=None,axis=2637):
    n=len(fp)
    if not len(reference)or reference.shape!=(n,10)or native.shape!=conditional.shape or native.shape!=(n,72):
        raise ValueError('input shape')
    g,eligible,rep=pair.speakers(x,fp,raw,neutral,safe)
    p=x['partition']
    use=x['support']
    if (use&~eligible).any()or(p[~eligible]>=0).any():raise ValueError('eligibility')
    a,b=np.triu_indices(10,1)
    m=len(a)
    pos=slots(native,reference)-1
    have=pos<72
    score=np.where(have,take(conditional,pos.clip(0,71)),0.).astype('f8')
    if not np.isfinite(score).all():raise ValueError('conditional logits')
    market={'matched':x['primary']}
    if extra is not None:
        for key,v in extra.items():
            if v.shape!=reference.shape or v.min()<0 or v.max()>=axis:raise ValueError('nomination')
            market[key]=v
    rank={k:pair.rankfield(z,axis)for k,z in market.items()}
    votes={k:np.zeros((n,m,2),'i4')for k in (*market,'all','close','control')}
    h=np.zeros((n,4),'i4')
    mask=np.array([1 if pair.hashlib.sha256(b'speaker:'+line.tobytes()).digest()[0]%2 else -1 for line in fp],'i1')
    strength=fp[:,0]
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
    mass=bits[strength].sum(1)
    for row,peer in pair.pairs(fp,rep,g,use):
        for lo in range(0,len(row),12000):
            i,j=row[lo:lo+12000],peer[lo:lo+12000]
            idx=i[:,None]*m+np.arange(m)
            support=x['split_support'][:,j].T
            opposite=p[i]!=p[j]
            match=(support&opposite).any(1)&(support&~opposite).any(1)
            # Tanimoto >= .50 requires 3 * shared >= total bit count.
            intersection=bits[strength[i]&strength[j]].sum(1)
            close=3*intersection>=mass[i]+mass[j]
            for k,allowed in enumerate((np.ones(len(i)),match,close&match,close)):
                h[:,k]+=np.bincount(i,weights=allowed,minlength=n).astype('i4')
            def record(key,z,cond):
                for ch,v in enumerate((cond,z*cond)):
                    votes[key][:,:,ch]+=np.bincount(idx.ravel(),weights=v.ravel(),minlength=n*m).reshape(n,m).astype('i4')
            for key,ranks in rank.items():
                r=ranks[j[:,None],reference[i]]
                direction=np.sign(r[:,a]-r[:,b])
                seen=(r[:,a]<=10)&(r[:,b]<=10)
                yes=match[:,None]&seen
                record(key,direction,yes)
                if key=='matched':
                    record('all',direction,seen)
                    record('close',direction,yes&close[:,None])
                    record('control',direction*mask[j,None],yes)
    for key,v in votes.items():
        if (np.abs(v[:,:,1])>v[:,:,0]).any():raise ValueError('invalid direction')
    np.testing.assert_array_equal(votes['control'][:,:,0],votes['matched'][:,:,0])
    return NS(a=a,b=b,n=n,h=h,votes=votes,margin=score[:,a]-score[:,b],unassisted=slots(x['primary'],reference),
         valid=use[:,None]&have[:,a]&have[:,b],sign=score)

def permit(f,source='matched',rule='standard'):
    vote=f.votes[source];n=vote[:,:,0];a,b=f.a,f.b
    strength=vote[:,:,1]/np.sqrt(n.clip(1))
    threshold=prior(f.margin)+1.645
    allowed=(n>=3)&f.valid
    if rule=='standard':pass
    elif rule=='protected':allowed&=a!=0
    elif rule=='head':allowed&=a==0
    elif rule=='dense':allowed&=(a>0)|(f.h[:,1,None]>=8)
    elif rule=='paired':allowed&=(a>0)|(n>=8)
    elif rule=='full':allowed&=n>=8
    elif rule=='repeated':allowed&=(a>0)|(f.votes['close'][:,:,1]>0)
    elif rule=='confirmed':allowed&=(a>0)|(f.unassisted[:,b]<=3)
    elif rule=='signed':allowed&=(a>0)|(f.margin<=0.)
    elif rule=='all_signed':allowed&=f.margin<=0.
    elif rule=='positive':allowed&=(a>0)|(f.sign[:,b]>=0)
    elif rule=='conservative':allowed&=(a>0)|((n>=8)&(f.sign[:,b]>=0)&(f.unassisted[:,b]<=3))
    elif rule=='measured':allowed&=(f.sign[:,b]>=0)
    elif rule=='flat':threshold=1.645
    else:raise ValueError('unknown variant')
    passage=np.zeros((f.n,10,10),bool)
    passage[:,a,b]=allowed&(strength>threshold)
    return passage

def decision(old,f,source='matched',rule='standard',depth=10):
    choice=advance(old,permit(f,source,rule),limit=depth)
    np.testing.assert_array_equal(old[:,depth:],choice[:,depth:])
    np.testing.assert_array_equal(np.sort(old),np.sort(choice))
    np.testing.assert_array_equal(old[f.h[:,0]==0],choice[f.h[:,0]==0])
    if rule=='protected':np.testing.assert_array_equal(choice[:,0],old[:,0])
    return choice

def options(old,f):
    out={k:decision(old,f,k)for k in f.votes}
    out['four']=decision(old,f,depth=4)
    for code in ('protected','head','dense','paired','full','repeated','confirmed','signed',
                 'all_signed','positive','conservative','measured','flat'):
        out[code]=decision(old,f,rule=code)
    return out
