"""Carry compatible challenges across recommendation lists with a protected prefix."""
from move22 import *
def portfolio():
    h=starts();choices=read(check(MID/'independent/widereg/live/cpu.npz',CPU))
    for key,name in [('old','registered_dominance'),('mild','registered_dominance_admitted'),
       ('hard','registered_dominance_native'),('graph','graph'),('guard','graph_native__guarded'),
       ('broad','admit_true')]:
        h[key]=choices[name]
    return {k:v[:N] for k,v in h.items()}
def where(menu,ids):
    return (menu[:,:,None]==ids[:,None]).any(2)
def transport(src,former,changed,protect=5,scope='old'):
    """Project older protected replacements onto a newer slate.

    Where more than one proposed substitution survives, pair the lowest-ranked
    incumbent first with the best unconsumed eligible proposal. An incumbent the
    old panel did not recommend stays protected unless explicitly varied.
    """
    shape=src.shape;assert former.shape==changed.shape==shape and shape[1]==K
    rows=np.arange(len(src))
    candidate=(~where(changed,former))&(~where(changed,src))
    challenged=~where(src,changed)
    if scope=='old':challenged&=where(src,former)
    elif scope=='free':pass
    else:raise ValueError(scope)
    challenged[:,:protect]=False
    position=np.broadcast_to(np.arange(K),shape)
    targets=np.argsort(~candidate,axis=1,kind='stable')
    idx=np.argsort(np.where(challenged,-position,K),axis=1,kind='stable')
    priority=take(changed,targets)
    allowed=take(challenged,idx)&take(candidate,targets)
    return idx,priority,allowed
def exchange(src,moves,select=None):
    idx,proposed,issued=moves
    if select is not None:issued=issued&select
    i,j=np.where(issued)
    out=src.copy();out[i,idx[i,j]]=proposed[i,j]
    return out
def simple_test():
    h=Audit();book=portfolio();claims={}
    for key in ('ind','joint'):
        src=book[key]
        for old,new in [('old','hard'),('old','mild'),('graph','guard'),('base','adapt'),('base','ind'),('base','joint')]:
            if new=='joint'and key=='ind':continue
            if new==key:continue
            for keep in (3,5,7,9):
                idx,act,ok=transport(src,book[old],book[new],keep)
                issued=exchange(src,(idx,act,ok),h.roster['safe'][:,None])
                result=h.compare(issued,key)
                tag=f'{key}.{old}_to_{new}.{keep}'
                claims[tag]=result
                if keep==5:print(tag,brief(result))
    report(OUT/'tails/redistribute.json',claims)
if __name__=='__main__':simple_test()
