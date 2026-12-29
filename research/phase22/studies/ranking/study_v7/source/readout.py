"""Score sealed original development forecasts only. No training module imports this evaluator."""
from vault import *
from scipy.special import stdtrit
def paired(delta,groups):
    """Paired fixed-policy sandwich interval clustered by the original chemical group."""
    g,i,n=np.unique(groups,return_inverse=True,return_counts=True)
    i=i.ravel();v=np.bincount(i,weights=delta);m=len(g)
    effect=delta.mean()
    if m<=1:return dict(delta=effect,n=len(delta),groups=m)
    ci=stdtrit(m-1,.975)*np.sqrt(m/(m-1))*np.linalg.norm(v-n*effect)/len(delta)
    best=np.argmax(v);omit=np.argsort(-v)[:min(m-1,3)]
    return dict(delta=effect,lo=effect-ci,hi=effect+ci,n=len(delta),groups=m,equalgroup=(v/n).mean(),up=(v>1.e-10).sum(),down=(v< -1.e-10).sum(),best=int(g[best]),minusbest=float((v.sum()-v[best])/(len(delta)-n[best])),minusthree=float((v.sum()-v[omit].sum())/(len(delta)-n[omit].sum())))
class Audit:
    def __init__(self):
        v=read(check(EARLY/'bank_dev.npz',BANK),'ok','q','pos','neg','groups','sim','family','support','fold','bank')
        eq(v['q'],np.arange(FULL))
        self.ok=v['ok'];self.groups=v['groups'];self.fold=v['fold'];self.sim=v['sim'];self.family=v['family'];self.support=v['support'];self.bank=v['bank']
        self.all=np.arange(FULL)
        self.acc=[np.sort(v[k].ravel())for k in ('pos','neg')]
        self.yes,self.no=[np.bincount(idx//P,minlength=FULL)for idx in self.acc]
        self.mix=(self.yes>0)&(self.no>0); self.pos=self.yes>0
        self.roster=roster();eq(self.roster['eligible'],np.flatnonzero(self.ok));eq(self.fold[:N],self.roster['fold'])
        assert self.yes.sum()==23253 and self.no.sum()==14172 and self.mix.sum()==6481 and self.pos.sum()==18164
        assert self.pos[N:].all() and len(np.unique(self.groups[self.pos]))==3407
        self.starts=starts()
        self.ref={k:self.flags(v)for k,v in self.starts.items()}
        for key,expected in [('ind',(.771439,13428,1464,19696,7895)),('base',(.770772,13428,1464,19568,7891)),('joint',(.811315,14342,1647,20222,8543))]:
            r=self.summary(self.ref[key])
            assert abs(expected[0]-r['map10'])<.00000051 and tuple(expected[1:])==tuple(r[t] for t in ('a1','w1','a10','w10')),(key,expected,r)
    def flags(self,orders,q=None):
        v=orders
        if q is None:q=self.all
        assert v.shape==(len(q),K)
        checkorder(v,np.flatnonzero(self.ok))
        where=q[:,None].astype('i8')*P+v
        a,w=[(idx[np.searchsorted(idx,where).clip(0,len(idx)-1)]==where)for idx in self.acc]
        yes,no=self.yes[q],self.no[q]
        c=a.cumsum(1)
        ap=(a*c/np.arange(1,K+1)).sum(1)/np.maximum(1,yes)
        choice=((a*(no[:,None]-w.cumsum(1))).sum(1)+.5*(yes-c[:,-1])*(no-w.sum(1)))/np.maximum(1,yes*no)
        return dict(map10=ap,choice=choice,hit10=c[:,-1]>0,recall10=c[:,-1]/np.maximum(1,yes),**{key+str(x):arr[:,:x].sum(1)for key,arr in [('a',a),('w',w)] for x in (1,3,10)})
    def summary(self,z,q=None):
        if q is None:q=self.all
        sub=self.pos[q];both=self.mix[q]
        return dict(n=len(q),positive=sub.sum(),map10=z['map10'][sub].mean(),choice=z['choice'][both].mean() if both.any() else None,hit1=z['a1'][sub].mean(),hit10=z['hit10'][sub].mean(),recall10=z['recall10'][sub].mean(),**{k:z[k].sum()for k in z if k[0]in 'aw'})
    def compare(self,orders,key,detail=True):
        src=self.starts[key]
        if len(orders)==N:orders=np.vstack([orders,src[N:]])
        eq(orders[N:],src[N:]);eq(orders[15874],src[15874])
        changed=np.any(orders!=src,1)
        q=np.flatnonzero(changed)
        ref=self.ref[key];new={k:v.copy()for k,v in ref.items()}
        for k,v in self.flags(orders[q],q).items():new[k][q]=v
        d=self.summary(new);d.update(dict(changed=len(q),lead_changed=(orders[:,0]!=src[:,0]).sum(),set_changed=(np.sort(orders,1)!=np.sort(src,1)).any(1).sum(),reference=key))
        delta=new['map10']-ref['map10'];n=np.flatnonzero(self.pos)
        d.update(paired(delta[n],self.groups[n]) if detail else dict(delta=delta[n].mean()))
        d['n']=len(orders);d.update({'net_'+k:(new[k]-ref[k]).sum()for k in new if k[0]in 'aw'})
        d['dchoice']=(new['choice']-ref['choice'])[self.mix].mean()
        if detail:
            d['by_fold']=[delta[:N][(self.fold[:N]==j)&self.pos[:N]].mean()for j in range(4)]
            d['by_distance']={}
            for name,x,y in [('close',.7,2),('middle',.5,.7),('distant',-2,.5)]:
                j=(self.bank==0)&self.pos&(self.sim>=x)&(self.sim<y)
                d['by_distance'][name]=paired(delta[j],self.groups[j])
            d['active_gained']=np.maximum(new['a10']-ref['a10'],0).sum()
            d['active_lost']=np.maximum(ref['a10']-new['a10'],0).sum()
        return d
if __name__=='__main__':
    q=Audit()
    for name,out in q.ref.items():
        print(name,q.summary(out),sig(q.starts[name]))
    print('similarity',np.quantile(q.sim[:N],[.1,.25,.5,.75,.9]))
    print('groups',[(int(k),int((q.groups==k).sum()),round(q.ref['ind']['map10'][(q.groups==k)&q.pos].mean(),4))for k in np.argsort(-np.bincount(q.groups))[:10]])
