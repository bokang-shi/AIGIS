"""Repeated molecular nomination supported by signed historical pair contrasts.

This post-processing study accepts only issued specialist lists, an existing
ten, trusted owner edges and historical measurements. No chemical group or
target identity is a routing feature.
"""
from concur22 import *
from pairs22 import contrast
from scipy.special import bdtr
def votes(book,inc):
    ids,x,p=aligned(book)
    valid=(ids<P)&(ids!=inc[:,0,None])
    return NS(ids=ids,x=x,p=p,src=inc,valid=valid)
def signals(d):
    z=contrast(d.ids,d.src[:,0,None],False)
    win=z['wins'].astype('i4');n=z['games'].astype('i4')
    p=np.ones(n.shape,'f8')
    test=win>0
    p[test]=1.-bdtr(win[test]-1,n[test],.5)
    z.update(probability=p,evidence=(2.*win-n)/np.sqrt(n+1.))
    return NS(**z)
def peer(d,edges):
    u,w=edges
    uniform=(w>0).astype('f')
    w=uniform/uniform.sum(1,keepdims=True).clip(.001)
    network=graph(len(d.ids),(u,w))
    return {k:speak(d.ids,v,d.ids,network)for k,v in d.p.items()}
def action(d,ev,a,pattern='new',alpha=.01,fraction=.5,personal='signed',min_games=6):
    usable=d.valid&(ev.probability<=alpha)&(ev.games>=min_games)
    if personal:usable&=d.p[personal]>.5
    if fraction>0:usable&=a[pattern]>=fraction-1.e-6
    score=a[pattern]+.15*d.p['value']+.05*ev.sign_margin+.03*d.p['importance']
    return point(score,d.ids,usable)
def apply(d,act,position=1):
    loc=np.full(len(d.ids),position-1,dtype='i2')
    return move(d.src,act.candidate,loc,act.valid)
def characterize(h,key,v,target=563):
    a=h.compare(v,key)
    y=h.starts[key][:N]
    pct=summary(h,key,y,v)
    positive=h.pos[:N];g=h.groups[:N]
    linked=np.unique(g[((v[:N]==target).any(1)|(y[:N]==target).any(1))&pct.change])
    # A diffuse comparison excluding all v. source changes involving the
    # specified receptor, preserving the original denominator.
    affected=((v[:N]==target).any(1)|(y[:N]==target).any(1))&pct.change
    active=h.acc[0];truth=active[(active<N*P)&(active%P==target)]//P
    groups=np.unique(g[truth])
    remaining=~np.isin(g,groups)
    a['without_target_edits']=subset(pct,~affected)
    a['without_target_groups']=subset(pct,remaining)
    a['without_group7']=subset(pct,g!=7)
    a['exposure']=dict(involved=len(linked),queries=len(truth),clusters=len(groups),
                        remaining_positive=int((remaining&positive).sum()))
    z=remaining&positive;a['remaining']=paired(pct.maps[z],g[z])
    return a
def scan():
    h=Audit();book=lists();results={}
    for key in ('ind','joint'):
        d=votes(book,h.starts[key][:N]);ev=signals(d)
        a=d.p if key=='ind'else peer(d,bags())
        seeds=(('signed',1.,'urgent'),('all',1.,'urgent'),('new',1.,'front'),('new',1.,'signed'),
               ('novelty',1.,'admitted'),('novelty',1.,'urgent'))if key=='ind'else(
             ('new',.5,'signed'),('new',.3333,'signed'),('new',.3333,None),
             ('all',.5,None),('novelty',.5,None),('signed',.5,'admitted'))
        for patt,level,inp in seeds:
            for alpha in (.05,.01,.001):
                actor=action(d,ev,a,patt,alpha,level,inp)
                v=apply(d,actor)
                tag=f'{key}.{patt}.{level}.{inp}.{alpha}'
                out=characterize(h,key,v)
                results[tag]=out
                if alpha==.01:print(tag,round(float(out['map10']),6),out['changed'],*brief(out)[3:7],*out['without_target_groups'][:4],flush=True)
    report(OUT/'actors/paired.json',results)
if __name__=='__main__':scan()
