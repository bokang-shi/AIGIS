"""Score held ranking opportunities and choose a constrained prefix."""
import numpy as np

PRIMARY='context'
ROWS=10
MODES=(PRIMARY,'fixed','first','one','free','active','reported','signed','response',
       'listwise','price','cautious','protect','frequency','mean','prior','repeat')
PRIOR=np.log(np.r_[np.arange(1.,11.),np.full(16,17.)])


def choose(offers,score,*,limit,first=False,locked=None,eligible=None):
    """Preserve locked cells exactly, including positions of out-of-scope nominees."""
    n,width=offers.shape
    start=offers[:,:ROWS]
    if width<ROWS or n==0 or score.shape!=offers.shape or not np.isfinite(score[offers>=0]).all():
        raise ValueError('Offer dimensions or non-finite score')
    real=offers>=0
    fixed=np.zeros_like(start,dtype=bool)
    if locked is not None:
        if locked.dtype!=bool or locked.shape!=fixed.shape or np.any(locked&(start<0)):
            raise ValueError('Invalid protected positions')
        fixed|=locked
    if eligible is not None:
        if eligible.ndim!=1 or eligible.dtype!=bool or offers.max()>=len(eligible):
            raise ValueError('Candidate role axis')
        supported=eligible[offers.clip(min=0)] & real
        fixed|=real[:,:ROWS]&~supported[:,:ROWS]
    else:
        supported=real
    if first:
        fixed[:,0]=True
    legal=supported.copy()
    legal[:,:ROWS] &= ~fixed
    priority=np.argsort(-np.where(legal,score,-np.inf),axis=1,kind='stable')
    insertion=priority>=ROWS
    use=np.take_along_axis(legal,priority,axis=1)
    use &= (~insertion)|(np.cumsum(use & insertion,axis=1)<=limit)
    # Gather the next unused choice at every available slot. Sparse original
    # lists need not fill all ten slots.
    index=np.argsort(~use,axis=1,kind='stable')[:,:ROWS]
    rank=np.take_along_axis(priority,index,axis=1)
    selected=np.take_along_axis(offers,rank,axis=1)
    selected=np.where(np.take_along_axis(use,index,axis=1),selected,-1)
    fill=np.cumsum(~fixed,axis=1)-1
    moved=np.take_along_axis(selected,fill.clip(min=0),axis=1)
    candidate=np.where(fixed,start,moved)
    if (candidate[fixed]!=start[fixed]).any():
        raise AssertionError('Fixed cell reassigned')
    if (candidate<0).sum()>(start<0).sum():
        raise AssertionError('Lost original nomination')
    return candidate


def decisions(z,raw,modes=MODES,*,locked=None,eligible=None):
    """Each mode is a fixed, development-only decision rule."""
    if not set(modes).issubset(MODES):
        raise ValueError('Unknown policy')
    positions=z.ids
    start=positions[:,:ROWS]
    columns={k:j for j,k in enumerate(z.names)}
    def field(name):
        return z.x[:,:,columns[name]].astype('f8')
    no_peer=field('contact_count')[:,0]==0
    def positive(key):
        return -np.logaddexp(0.,-raw[key].astype('f8'))
    event=positive('active')
    reported=positive('observed')
    conditional=positive('response')
    response=reported+conditional
    score=.6*event+.4*response
    similarity=field('best_blend')
    prior=field('strength')
    agreement=field('common_value')
    recurrent=field('count')>=2
    sources={
        'active':event,
        'reported':reported,
        'signed':response,
        'response':conditional,
        'listwise':raw['order'],
        'price':score-.35*PRIOR,
        'cautious':score+.5*conditional-.25*PRIOR,
        'frequency':prior+4.*(field('supply_first')+.3*field('supply_rate')),
        'mean':prior+4.*field('chem_value'),
        'prior':prior+4.*agreement,
        'repeat':score
    }
    answers={}
    limits={'one':1,'fixed':0,'free':10}
    for mode in modes:
        value=sources.get(mode,score)
        pool=positions if mode!='repeat' else np.where(recurrent|(prior>0.),positions,-1)
        choice=choose(pool,value,limit=limits.get(mode,2),first=(mode=='first'),locked=locked,eligible=eligible)
        if mode=='protect':
            choice[similarity[:,0]<.35]=start[similarity[:,0]<.35]
        choice[no_peer]=start[no_peer]
        answers[mode]=choice
    return answers
