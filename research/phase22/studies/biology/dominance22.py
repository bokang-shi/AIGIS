"""Cross-expert evidence for admission under competing activity and weak returns."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit,log_expit
import sys,os,time,json
from types import SimpleNamespace as Box
from signal_issue22 import field,anchors,top,BASE,N,T,THREADS,FRONTIER,BALANCED,sha,save,note,log
PLAN=Path(__file__).with_name('REJECTION.md')
METHODS={
  'chem':{0:1.},
  'bio':{1:1.},
  'combined':{0:.12,1:.18,5:.41,7:.29},
  'moved':{0:.12,2:.18,6:.41,8:.29},
  'extended':{7:1.},
  'observations':{4:1.},
}
def pack(ix):
    (parts,z),proof=field(ix,Q,AXIS,FOLD)
    cols=[z,parts['observed'],parts['weak'],parts['yield'],parts['conditional'],parts['duel'],parts['crossed']]
    x=np.stack(cols)
    return x,proof
def combine(entries):
    assert abs(sum(entries.values())-1)<1.e-7
    shape=(N,T)
    a=np.empty((7,*shape),'f')
    for k in range(7):
        a[k].fill(0)
        for i,v in entries.items():a[k]+=v*CACHE[i][k].astype('f')
    hit,report,weak,weighted,sign,duel,both=a
    p=expit(hit);m=expit(report)
    s=expit(.38*sign+.4*duel+.22*both)
    pos=(p.clip(1.e-8)**.48)*(m.clip(1.e-8)**.52)*(s.clip(1.e-8)**.52)
    danger=np.sqrt(expit(weak)*m*(1.-s))
    v=.45*log_expit(hit)+.30*log_expit(weighted)+.25*log_expit(report)
    odds=np.log(pos+1.e-6)-np.log(danger+.0001)
    carrier=np.sqrt(np.maximum(0.,expit(duel)*expit(both)))
    return Box(p=pos,w=danger,y=expit(weighted),s=s,d=carrier,rank=v,odds=odds,observed=m)
def utility(x):
    scale=np.maximum(.01,np.max(x.w,axis=1,keepdims=True))
    rarity=-np.log(.001+x.w)
    base=x.rank+.4*np.log(.001+x.s)
    yield 'rank',base
    yield 'odds',base+.32*rarity
    yield 'logit',np.log(.000001+x.p)+.38*x.odds
    yield 'active_only',x.p
    yield 'reliability',base+np.log(.25+x.d)
    yield 'agreement',base+np.log(.15+x.s)+.45*np.log(.04+x.d)
    yield 'response',x.rank+np.log(.04+x.s)+.25*rarity
    yield 'first',x.rank+np.log(.02+x.s)+.45*np.log(.04+x.d)-.9*(x.w/scale)
    for k in (.10,.18,.32,.50,.75):
        # Loss is bounded for very small detection probabilities.
        yield 'exposure_'+str(k),base+k*(rarity+.7*np.log(.03+x.d))
        yield 'joint_cost_'+str(k),base+k*rarity*(1.-x.p)+.10*np.log(.1+x.s)
        yield 'conditional_cost_'+str(k),np.log(x.p+1.e-7)-k*np.log(.08+x.w/scale)
    yield 'active_guard',x.p-.25*x.w
    yield 'expected_yield',.75*x.y+.25*x.p-.15*x.w
    yield 'reward_margin',np.log(.0001+x.p)-.4*np.log(.01+x.w)
def decisions(x,tag,anchor):
    chem=CHEM
    here=np.searchsorted(AXIS,anchor)
    np.testing.assert_array_equal(AXIS[here],anchor)
    row=np.arange(N);r=row[:,None]
    def take(src,idx):return (src.p[r,idx],src.w[r,idx],src.s[r,idx],src.odds[r,idx])
    p,w,h,y=take(x,here)
    c,b,t,z=take(chem,here)
    def action(name,up,slots,proof,penalty,criterion):
        # Proposal and support gate refer to the entire eligible universe.
        # Only one replacement can be made. It enters the existing vacancy.
        utility=up.copy()
        utility[r,here]=-np.inf
        utility[~proof]=-np.inf
        best=utility.argmax(1)
        present=np.isfinite(utility[row,best])
        cost=penalty[:,slots:]+.03*(9.-np.arange(slots,10))
        out=slots+np.argmin(cost,axis=1)
        ch=row,best
        old=row,out
        valid=present&criterion(old,ch)
        res=anchor.copy()
        res[row[valid],out[valid]]=AXIS[best[valid]]
        return tag+'__'+name,res
    # Separate increasing coverage, preferring the right sign and avoiding a
    # likely negative. The absolute cutoffs do not depend on other queries.
    gain=np.sqrt(x.p*chem.p)*np.sqrt(x.s*x.d)
    protected=(x.p>.035)&(chem.p>.01)&(x.s>.72)&(x.d>.65)
    strong=(x.p>.17)&(chem.p>.08)&(x.s>.85)&(x.d>.74)
    cheap=p+.20*c-.35*w
    def endorsed(old,ch):
        return ((x.p[ch]>p[old]*2+.04)&(x.odds[ch]>y[old]+1.5)&(chem.p[ch]>c[old])&
                (x.w[ch]<=w[old]+.01)&(x.p[ch]>.15))
    def avoid(old,ch):
        return ((w[old]>.28)&(h[old]<.35)&(t[old]<.57)&(x.p[ch]>=p[old]*.45)&
                (x.w[ch]<.055)&(x.odds[ch]>=y[old]+2.))
    def decisive(old,ch):
        return ((x.p[ch]>p[old]*1.5+.17)&(x.odds[ch]>y[old]+1.)&
                (chem.p[ch]>c[old]*1.3+.015)&(x.w[ch]<=w[old]+.02))
    veto=x.s*x.p*x.d
    for n in (3,7):
        yield action('gain'+str(n),gain,n,strong,cheap,decisive)
        yield action('support'+str(n),gain,n,protected,cheap,endorsed)
        yield action('remove'+str(n),veto,n,protected,p-.85*w-.13*b,avoid)
        yield action('protein'+str(n),veto,n,(x.p>.15)&(x.s>.82),p-.30*w,lambda a,j:
            (x.p[j]>p[a]+.1)&(x.odds[j]>y[a]+1.)&(x.w[j]<=w[a]+.02))
    challenge=np.sqrt(p*c)*h
    best=1+np.argmax(challenge[:,1:3],axis=1)
    for n,valid in [('agreement',(challenge[row,best]>challenge[:,0]+.35)&(z[row,best]>z[:,0]+1.)&
                             (y[row,best]>y[:,0]+1.)&(h[row,best]>.85)&(t[row,best]>.7)),
                    ('opposition',(w[:,0]>.5)&(b[:,0]>.28)&(p[row,best]>.12)&(c[row,best]>.03)&
                             (h[:,0]<.16)&(h[row,best]>.82)&(t[row,best]>.65))]:
        res=anchor.copy()
        res[valid,0]=anchor[row[valid],best[valid]];res[row[valid],best[valid]]=anchor[valid,0]
        yield tag+'__'+n,res
    # A challenger needs consistent evidence on two axes to invert a
    # particular adjacent pair. Never propagate a promotion more than once.
    for k,amount in enumerate((.015,.10)):
        res=anchor.copy();moved=np.zeros(N,bool)
        for j in range(1,9):
            v=(~moved)&(p[:,j+1]>p[:,j]+amount)&(c[:,j+1]>c[:,j]+.005)&(h[:,j+1]>.7)&(
                z[:,j+1]>z[:,j]+.8)&(y[:,j+1]>y[:,j]+.8)&(w[:,j+1]<=w[:,j]+.02)
            res[v,j:j+2]=anchor[v,j:j+2][:,::-1]
            moved|=v
        yield tag+'__adjacent'+str(k),res

def issue(key):
    m=CHEM if key=='chem'else combine(METHODS[key])
    orders={};start=time.monotonic()
    for name,ranking in utility(m):orders[name]=top(ranking,AXIS)
    for n in ('ind','joint'):
        for option,v in decisions(m,n,HEAD[n+'__latest']):orders[option]=v
    for x in orders.values():
        assert x.shape==(N,10) and np.isin(x,AXIS).all()and(np.diff(np.sort(x,axis=1),axis=1)>0).all()
    h=save(DIR/(key+'.npz'),**orders)
    log('ISSUE',key,len(orders),h,time.monotonic()-start)
    return key,dict(packet=h,methods=list(orders),contributors={str(k):v for k,v in METHODS[key].items()})
def run(unit):
    global HEAD,Q,AXIS,FOLD,CACHE,CHEM,DIR
    DIR=BASE/unit
    DIR.mkdir(exist_ok=True,parents=True)
    assert not (DIR/'issued.json').is_file()
    HEAD,Q,AXIS,FOLD=anchors()
    use=sorted({k for weights in METHODS.values()for k in weights})
    with ThreadPoolExecutor(max_workers=min(4,THREADS))as pool:
        mapped=list(pool.map(pack,use))
    CACHE={k:values for k,(values,doc)in zip(use,mapped)}
    MEMO={str(k):doc for k,(values,doc)in zip(use,mapped)}
    CHEM=combine(METHODS['chem'])
    with ThreadPoolExecutor(max_workers=min(5,THREADS))as pool:
        cards=dict(pool.map(issue,METHODS))
    stamp=note(DIR/'issued.json',dict(code=sha(__file__),plan=sha(PLAN),controls=[BALANCED,FRONTIER],
            signed=MEMO,series=cards,job=os.environ['PBS_JOBID'],labels=False))
    log('SEALED',stamp)
if __name__=='__main__':run(sys.argv[1])
