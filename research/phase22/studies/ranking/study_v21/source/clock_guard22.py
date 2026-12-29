"""Prior-only response penalties with an explicit low-coverage fallback.

Use only authentic full/near-plus-remote releases issued under a 2023
calibration cutoff. The v14 diagnostics are explicitly excluded. The menu
contains only targets visible on one of the original twenty-three score
and message lists. Hidden challenge targets and current rankers never
provide nominations or magnitudes. Every policy is shared between clocks.
"""
from vault import *
from types import SimpleNamespace as NS
TARGET=OUT/'retrospective/clock_guard'
SCOPE=ARCHIVE/'multiyear_rkConfirmBC'
PINS={'Guard':'e975319208358627dfa153dd4347cd0085e1033fd5a2affad93136457dab7b7c',
      'Dated':'ca3ab07b63d3465c5368467a041715880e00cb07bc95293bd94329a66e020c38'}
def extract(case):
    front=file(check(SCOPE/(case+'_registered.json'),PINS[case]))
    assert front['configuration']==case and not front['measures']
    check(HERE/'clock_union22.py',front['script'])
    prior=front['issuance'];claim=prior['likelihood']['union']
    raw=read(check(SCOPE/(case+'_union_scores.npz'),claim['registration']))
    for name,h in claim['layers'].items():assert sig(raw[name])==h
    for key,field in [('row','rows'),('col','targets')]:
        assert sig(raw[key].astype('i8'))==front['receiver'][field]
    q=np.flatnonzero(roster()['safe']);axis=roster()['eligible']
    assert sig(axis)==front['receiver']['axis']
    source=prior['columns']
    safe=[k for k in source if k in ('direct','message','far')or k.startswith(('full_','union_'))]
    assert len(safe)==23
    n=len(q);row=np.arange(n)[:,None]
    original=read(check(SCOPE/(case+'_issued.npz'),prior['tabulation']),*safe)
    table=np.column_stack([original[k]for k in safe])
    for k,v in original.items():assert sig(v)==source[k]and v.shape==(n,K)
    mask=np.zeros((n,S),bool);mask[row,table]=True
    counts=mask.sum(1);height=int(counts.max())
    candidates=np.full((n,height),-1,'i2')
    i,j=np.nonzero(mask)
    slots=np.arange(len(i))-np.repeat(np.cumsum(counts)-counts,counts)
    candidates[i,slots]=j
    ids=np.arange(n)[:,None]*S+candidates.clip(min=0)
    contacts=raw['row'].astype('i8')*S+raw['col'];assert np.all(np.diff(contacts)>0)
    found=np.searchsorted(contacts,ids)
    present=candidates>=0
    eq(contacts[found[present]],ids[present])
    found[~present]=0
    def project(k):return np.where(present,raw[k][found],0.)
    active=project('active');mass=project('mass');weak=project('weak')
    product=np.sqrt(active*mass)
    def order0(field):
        z=np.where(present,field,-1.e10)
        return np.take_along_axis(candidates,np.argsort(-z,axis=1,kind='stable')[:,:10],axis=1)
    for name,v in [('product',product),('active',active),('safeguard',product-.12*weak),('charge',product-.38*weak)]:
        eq(order0(v),original['union_'+name+'_opened'])
    initial={key:original[name]for key,name in [('message','message'),('far','far'),('solo','direct'),
         ('product','union_product_opened'),('safeguard','union_safeguard_opened'),('exposure','union_active_opened')]}
    def prior_strength(key):
        a=original[key][:,:,None]==candidates[:,None,:]
        return np.max(a/np.arange(1,11)[None,:,None],axis=1)
    # Multiplicity estimated on observed prior scores only.
    breadth=np.maximum(0.,active.sum(1,keepdims=True)-active.max(1,keepdims=True))
    multi=np.clip((breadth-.09)/.50,0.,1.)
    observed=weak/(weak+.10)
    proportion=weak/(active+weak+.03)
    risk=observed*proportion**2
    base=prior_strength('message')
    shelter=prior_strength('far')
    helper=np.sqrt(base*shelter)
    def predict(v):return order0(np.asarray(v))
    alternatives={
        'saturation':predict(product*(1.-.55*risk)),
        'strong':predict(product*(1.-.90*risk)),
        'ratio':predict(product*(1.-.45*proportion)),
        'adaptive':predict(product-.12*weak*(1.-.86*multi)),
        'curriculum':predict(product-.12*weak*(1.-.9*multi)*proportion),
        'attenuated':predict(product-.12*weak*proportion**2),
        'graded':predict(product-.12*weak*np.exp(-active/.05)),
        'support':predict(product-.10*weak*observed),
        'hybrid':predict(product-.06*weak*proportion),
        'pressure':predict(product-.04*weak),
        'cap':predict(product-.08*np.minimum(weak,.12)),
        'coverage':predict((product*(1.-multi)+active*multi)*(1.-.65*risk)),
        'consensus':predict(product*(1.-.65*risk)+.015*multi*helper),
        'correlated':predict(product-.08*weak*proportion+.018*multi*base),
        'rescue':predict(product-.12*weak*(1-.85*multi)+.01*multi*base),
        'mixed':predict((product-.08*weak)*(1.-.75*multi)+.015*multi*base),
        'prior':predict((product-.06*weak)+.012*base),
    }
    for cut,k in ((.25,'some'),(.5,'several'),(1.,'panel')):
        alternatives[k]=np.where(breadth>=cut,initial['message'],initial['safeguard'])
    output={name:axis[v]for name,v in {**initial,**alternatives}.items()}
    for v in output.values():checkorder(v,axis)
    meta=dict(earlier=PINS[case],registration=front['issuance']['tabulation'],scores=claim['registration'],
             identity=sig(q),eligible=sig(axis),menu=sig(candidates),records=int(present.sum()),
             across=counts.max(),authority=source['message'],orders={k:sig(v)for k,v in output.items()})
    return output,meta
def issue():
    p=TARGET/'forecasts.json'
    assert not p.exists()
    prior={}
    for k in PINS:
        ordered,prior[k]=extract(k)
        target=TARGET/(k+'.npz')
        npz(target,**ordered);prior[k]['packet']=sha(target)
    report(p,dict(issued=prior,source=sha(Path(__file__)),earlier=2023,receivers=18323,
       assay_input=False,ref='product',primary='saturation',repeat='adaptive',study='historical order adjustment'))
    print('issued',sha(p))
if __name__=='__main__':issue()
