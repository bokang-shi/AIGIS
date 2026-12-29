"""Separate assay prevalence, ligand-specific direction and series effects.

Predictions never use the development outcomes. This reader measures whether
a model distinguishes opposite directions on the same unordered receptor
pair and how the paired gains distribute across chemical groups.
"""
from extended_blindread22 import *
from extended_pairs22 import ledger,cell
from extended_offer22 import packets
from surface22 import REG,PINS
def lenses(x,prior,p):
    delta={k:t[p.left]-t[p.right]for k,t in x.items()}
    defaults={}
    for name,bank in [('cp',prior.cp),('wide',prior.w)]:
        a,w,l,b=cell(bank,p.active,p.negative)
        defaults[name+'_prior']=bank.logits[p.active]-bank.logits[p.negative]
        defaults[name+'_active']=np.log((1.+bank.positive[p.active])/(1.+bank.positive[p.negative]))
        defaults[name+'_pair']=np.log((w+.5)/(l+.5))
        defaults[name+'_tested']=np.log((1.+bank.positive[p.active]+bank.weak[p.active])/
                                    (1.+bank.positive[p.negative]+bank.weak[p.negative]))
    defaults['pool_pair']=defaults['cp_pair']+.75*defaults['wide_pair']
    defaults['pooled']=defaults['cp_prior']+.75*defaults['wide_prior']
    return {**delta,**defaults}
def reduce_rows(h,z,p,masks):
    out={}
    for name,keep in masks.items():
        if not keep.any():continue
        q,j,c=np.unique(p.query[keep],return_inverse=True,return_counts=True)
        g=h.groups[q]
        def score(x):
            return np.bincount(j,weights=(x[keep]>0).astype('f')+.5*(x[keep]==0))/c
        accuracy={k:score(v)for k,v in z.items()}
        ref=next(iter(accuracy.values()))
        out[name]=dict(count=len(q),pairs=int(keep.sum()),groups=len(np.unique(g)),
                scores={k:dict(mean=v.mean(),**paired(ref-v,g))for k,v in accuracy.items()})
    return out
def reversible(h,z,p):
    t,u=p.active,p.negative
    key=np.minimum(t,u).astype('i8')*P+np.maximum(t,u)
    y=t<u
    opposites=np.intersect1d(key[y],key[~y])
    summaries={}
    for cutoff in (1,3,10):
        count=0;examples=0;groups=set();total=set();r={k:[]for k in z}
        mass=[];mixed=np.zeros(len(y),bool)
        for pair in opposites:
            yes=(key==pair)&y;no=(key==pair)&~y
            if min(yes.sum(),no.sum())<cutoff:continue
            where=yes|no
            mixed|=where
            count+=1;examples+=int(where.sum());groups.update(h.groups[p.query[where]]);total.update(p.query[where])
            for name,v in z.items():
                # Express all predictions in canonical orientation before scoring.
                x=v[where]*np.where(y[where],1.,-1.)
                r[name].append(auc(y[where],x))
            mass.append(int(yes.sum()*no.sum()))
        if not count:continue
        summaries[str(cutoff)]=dict(target_pairs=count,comparisons=sum(mass),measured=examples,groups=len(groups),
           queries=len(total),scores={k:dict(pair_mean=np.mean(v),weighted=np.average(v,weights=mass))for k,v in r.items()})
        print('reversals',cutoff,count,len(total),sum(mass),*[k+'='+str(round(np.mean(r[k]),4))
                  for k in ('common','chemical','pair_strict','dual','cp_prior') if k in r])
    return summaries,np.isin(key,opposites)
def groups(h,d,p,z,prior):
    u=p.query
    epoch=h.groups[u]
    weights=1./np.bincount(u)[u]
    status={k:(a>0).astype('f')+.5*(a==0)for k,a in z.items()}
    acc=read(check(REG/'axis.npz',PINS['axis.npz']),'legacy_acc')['legacy_acc']
    delta=(status['common']-status['chemical'])*weights
    changes=np.bincount(epoch,weights=delta)
    modes=packets(d.q)
    out=[]
    for group in np.argsort(-np.abs(changes))[:35]:
        ok=epoch==group;idx=np.unique(u[ok]);q,t=np.unique(np.column_stack((p.active[ok],p.negative[ok])),axis=0,return_counts=True)
        bypair=[]
        for (first,second),n in zip(q,t):
            mask=ok&(p.active==first)&(p.negative==second)
            counts={}
            for k,bank in [('cp',prior.cp),('w',prior.w)]:
                a,w,l,b=cell(bank,np.asarray(first),np.asarray(second))
                counts[k]=[int(a),int(w),int(l),int(b)]
            bypair.append(dict(active=str(acc[first]),weak=str(acc[second]),n=int(n),
                active_support=h.support[first],weak_support=h.support[second],mass=delta[mask].sum(),
                common=status['common'][mask].mean(),chemical=status['chemical'][mask].mean(),historical=counts))
        bypair.sort(key=lambda v:-abs(v['mass']))
        flags={k:h.summary(h.flags(v[idx],idx),idx)for k,v in modes.items()}
        out.append(dict(group=int(group),role=int(h.fold[idx[0]]),n=len(idx),pairs=int(ok.sum()),weight=changes[group],
            receiver=float(np.median(h.sim[idx])),forecasts=flags,
            accuracy={k:np.sum(v[ok]*weights[ok])/len(idx)for k,v in status.items()},contrasts=bypair[:8]))
    return out
def execute(names,tag):
    d=questions();x,receipts=scored(names,d);h=Audit()
    p,m,ok,present=comparisons(h,d,x)
    l=ledger();z=lenses(x,l,p)
    reversal,m['reversible']=reversible(h,z,p)
    m['one_way']=~m['reversible'];g=h.groups[p.query]
    m['omit_winners']=~np.isin(g,[10,20,21]);m['distant_omit']=m['novel']&m['omit_winners']
    for name,bank in [('cp',l.cp),('wide',l.w)]:
        same,w,lost,both=cell(bank,p.active,p.negative)
        m[name+'empirical_unknown']=(w+lost)==0
        m[name+'empirical_agree']=w>lost
        m[name+'empirical_contradict']=lost>w
        m[name+'empirical_even']=(lost==w)&(w>0)
    m['dual_unknown']=m['cpempirical_unknown']&m['wideempirical_unknown']
    m['both_rare']=~np.isin(h.support[p.active],['101-500','501+'])&~np.isin(h.support[p.negative],['101-500','501+'])
    m['pair_conflict']=(h.support[p.active]=='501+')&(h.support[p.negative]=='501+')
    m['aligned_known']=z['cp_prior']>0
    m['against_prior']=z['cp_prior']<0
    b=read(check(EARLY/'biology.npz',BIO),'seq','esm','family','mf','pathway','physical')
    for k,t in b.items():
        a=t[p.active,p.negative]
        nonzero=a[a>0]
        if len(nonzero):
            cutoff=np.median(nonzero)
            m[k+'_top']=a>=cutoff;m[k+'_low']=a<cutoff
    effects=reduce_rows(h,z,p,m)
    examples=groups(h,d,p,z,l)
    for ex in examples[:6]:
        a=ex['contrasts'][0]
        print('group',ex['group'],ex['n'],a['active'],a['weak'],a['historical'],round(ex['weight'],1),
             *[(k,round(s['map10'],4),s['a1'],s['w1'],s['w10'])for k,s in ex['forecasts'].items()])
    for k in ('all','novel','distant_omit','reversible','one_way','pair_conflict','against_prior','dual_unknown'):
        part=effects[k];print(k,part['count'],*[m+'='+str(round(part['scores'][m]['mean'],4))
                  for m in ('common','chemical','pair_strict','cp_prior','cp_pair','pooled')if m in part['scores']])
    report(TESTS/'assessment'/(tag+'.json'),dict(source=sha(Path(__file__)),reader=sha(HERE/'extended_blindread22.py'),
        measurements=d.doc,sources=receipts,bank=BANK,biology=BIO,reference=names[0],ledger=l.digest,
        strata=effects,series=examples,reversals=reversal))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('tag');arg.add_argument('models',nargs='+')
    a=arg.parse_args();execute(a.models,a.tag)
