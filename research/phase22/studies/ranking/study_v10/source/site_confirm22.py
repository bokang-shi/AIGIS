"""Seal matched applications to positions one and two without outcomes.

Only causal historical restrictions are used in each refit. Counterfactual
comparators receive the same historical pair and molecule applicability mask.
A secondary coverage section allows each competing descriptor to impose
its own closest-ligand criterion. Ranking at positions 3–10 is untouched.
"""
from site_sensitivity22 import *
BASIC=('hetero','ring')
ALTERNATIVES=('stereo','family','paths','torsions','atom','surface','edges','anatomy')
def baseline(r):
    m=file(PATH/'manifest.json')
    check(PATH/'manifest.npz',m['assets'])
    assert m['test']==r.source and m['codes']==sig(r.d.pair)
def select(r,name):
    p=PATH/(name+'.json')
    m=file(p)
    assert m['test']==r.source and m['requests']==sig(r.requests)
    d=read(check(p.with_suffix('.npz'),m['packet']))
    assert all(x.shape==(len(r.selected),len(r.requests))and np.isfinite(x).all()for x in d.values())
    return NS(**d,receipt=sha(p))
def old(start,order,group):
    folder=LOCATION/group/'offers'
    spec=file(folder/'seal.json')['orders'][start];assert spec['start']==sig(order)
    z=read(check(folder/(start+'.npz'),spec['path']),'centred_minor')['centred_minor']
    assert sig(z^order)==spec['orders']['centred_minor']
    return z[:,0]!=0
def criteria(r,v,extra):
    base=v['hetero'];top=v['ring']
    first='polarity'
    own=.70*base.centred+.30*top.centred
    out={first:(own,base.near,.20)}
    if extra:
        out['hetero']=(base.centred,base.near,.20)
        out['ring']=(top.centred,base.near,.20)
        out['unweighted']=(.70*base.plain+.30*top.plain,base.near,.20)
        out['closest']=(.70*base.knn+.30*top.knn,base.near,.20)
        out['abstain']=(np.zeros_like(own),base.near,.20)
        for name in ALTERNATIVES:
            comp=v[name]
            out['fixed_'+name]=(comp.centred,base.near,.20)
            out['own_'+name]=(comp.centred,comp.near,.20)
            # The unsupervised similarity contrast uses uniform fragment
            # weights regardless of historical signs.
            out['uniform_'+name]=(comp.plain,base.near,.10)
        out['minority']=(np.ones_like(own),base.near,.20)
    return out
def seal(name,extra):
    r=register();baseline(r)
    features={k:select(r,k)for k in (BASIC+ALTERNATIVES if extra else BASIC)}
    conditions=list(r.selected)
    families=criteria(r,features,extra)
    candidates={};about={}
    active=r.active[:,r.pairid]
    prior=r.prior[:,r.pairid]
    for slot,plan in r.plans.items():
        ix=plan['index'];ok=plan['present']
        use=np.flatnonzero(ok);p=np.searchsorted(r.requests,ix[use]);eq(r.requests[p],ix[use])
        side=plan['orientation'][use]
        legal=active[:,p]&(prior[:,p]*side<0.)
        decisions=np.zeros((len(families),len(conditions),len(r.q)),bool)
        for j,(key,(score,close,minimum))in enumerate(families.items()):
            e=score[:,p]*side if key!='minority'else score[:,p]
            admit=legal&(close[:,p]>=.38)&(e>minimum)
            decisions[j][:,use]=admit
        for tag,previous in [('original','disjoint'),('strict','strict')]:
            expected=old(slot,plan['base'],previous)
            eq(expected,decisions[0,conditions.index(tag)])
        candidates[slot]=np.packbits(decisions,axis=-1,bitorder='little')
        about[slot]=dict(legal=legal.sum(1).tolist(),changes=decisions.sum(2).tolist(),raw=sig(decisions),
                orders=sig(plan['base']))
        log(slot,'changed',decisions[0].sum(1).tolist())
    p=PATH/(name+'.npz');assert not p.exists()
    npz(p,q=r.q,**candidates)
    report(p.with_suffix('.json'),dict(source=sha(Path(__file__)),read=sha(PATH/'manifest.json'),
        methods=list(families),filters=conditions,features={k:t.receipt for k,t in features.items()},
        packet=sha(p),issued=about))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('name');a.add_argument('--controls',action='store_true')
    cfg=a.parse_args();seal(cfg.name,cfg.controls)
