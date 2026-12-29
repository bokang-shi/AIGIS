"""Apply historical local contrast to an ordered candidate pair.

One receptor-pair fit is shared across all callers. No labels or series
memberships enter the decision. The challenger must already be nominated.
A leading target can be protected by order depth, historical coverage or
its pair's cross-scaffold diagnostic, depending on the declared variant.
"""
from site_prob22 import INVENTORY,ORIGIN,KINDS,LOCATION
from isomer_offer22 import full,pair_cards,packets,promote
from frontier_lists22 import BAL
from vault import *
from types import SimpleNamespace as NS
import argparse
FRONT='34845527206269b4b2d7c821b20b15ca1a8f7e900c07fe64e9bba2cdc4b007d4'
def lookup(which,d):
    base=LOCATION/which
    m=file(base/'complete.json')
    assert m['origin']==ORIGIN and m['inventory']==INVENTORY
    check(HERE/'site_prob22.py',m['issuer'])
    fields={};valid=None
    for kind in KINDS:
        p=base/(kind+'.json')
        c=file(check(p,m['files'][kind]))
        assert c['recipe']['filter']==which and c['recipe']['channel']==kind
        assert c['recipe']['issuer']==m['issuer']and c['recipe']['panel']==ORIGIN
        v=read(check(p.with_suffix('.npz'),c['output']))
        if valid is None:valid=v['valid']
        eq(valid,v.pop('valid'))
        for k,h in c['slots'].items():assert sig(v[k])==h and len(v[k])==len(d.query)
        fields[kind]=NS(**v)
    return NS(**fields,valid=valid,hash=sha(base/'complete.json'))
def design(d,m,strict):
    a=m.hetero
    s=m.surface
    r=m.ring
    h=m.atom
    e=m.edges
    f=m.anatomy
    def vote(x):return .45*x.present+.20*x.block+.20*x.delta+.15*x.robust
    def direct(x):return .58*x.vote+.22*x.delta+.20*x.present
    def joint(x):return .50*x.delta+.20*x.present+.30*x.weighted_centroid
    historical,quality=pair_cards(d)
    arch=historical['prior']
    def expand(v):return np.repeat(v,np.diff(d.requests))
    size=quality['size']
    mass=quality['fraction']
    classes=np.minimum(d.stats[:,1],d.stats[:,2])
    marker=vote(a)
    contact=.58*marker+.23*vote(r)+.19*vote(s)
    body=.58*joint(a)+.17*joint(r)+.17*joint(s)+.08*joint(h)
    centered=.70*a.weighted_centroid+.30*r.weighted_centroid
    same=.60*a.robust+.20*s.robust+.20*r.robust
    u=NS(robust=same,marker=marker,body=body,contact=contact,sign=direct(a),
         ring=vote(r),shape=vote(s),edge=vote(e),atom=vote(h),anatomy=vote(f),
         peak=a.strong,centred=centered,local=a.knn,identity=a.weighted_knn,
         rank=a.strong-.25*arch,past=arch,expected=historical['primary'])
    z=NS(eligibility=m.valid,size=size,minority=expand(classes),fraction=mass,
       exposure=a.support,width=a.mass,agreement=a.peak,near=a.similarity,nearest=quality['nearness'],
       blocks=quality['blocks'])
    if strict:
        n=np.repeat(np.add.reduceat(d.strict.astype('i4'),d.ptr[:-1]),np.diff(d.requests))
        yes=np.repeat(np.add.reduceat(((d.polarity>0)&d.strict).astype('i4'),d.ptr[:-1]),np.diff(d.requests))
        u.past=(2.*yes-n)/(n+2.)
        z.size=n;z.minority=np.minimum(yes,n-yes)
    else:
        z.auc=quality['auc'];z.loss=quality['error']
    return u,z
def paired_score(d,base,q,entry):
    a=base[:,1:];b=base[:,:1]
    idx=(np.minimum(a,b).astype('i8')*P+np.maximum(a,b))*N+q[:,None]
    loc=np.searchsorted(d.key,idx).clip(max=len(d.key)-1)
    ok=(d.key[loc]==idx)&entry[1].eligibility[loc]
    sign=np.where(a<b,1.,-1.).astype('f')
    def masked(x):return np.where(ok,x[loc],0.)
    return NS(**{k:masked(x)*sign for k,x in vars(entry[0]).items()},
              **{k:masked(x)for k,x in vars(entry[1]).items()},present=ok)
def rules(v,strict=False):
    out={}
    place=np.arange(1,K)[None,:]
    scope=place==1
    small=place<3
    broad=place<5
    enough=(v.size>=20)&(v.minority>=5)
    many=(v.size>=45)&(v.minority>=10)
    transfer=(v.near>=.38)
    balanced=(v.past<-.05)&(v.past>-.86)
    resistant=(v.past<0.)&(v.marker>0.)
    concordant=(v.shape>0.)&(v.ring>0.)
    contrast=(v.peak>.04)&(v.centred>.025)&(v.robust>0.)
    footprint=enough&transfer&contrast&balanced
    quality=many&transfer&contrast&balanced
    def admit(key,gain,access,level,drag=.125):
        score=gain-drag*np.log(place)
        valid=access&v.present&(score>level)
        out[key]=(score,valid)
    for label in ('marker','edge','anatomy','atom','shape','ring','body','sign','contact','local','identity','robust','centred','peak'):
        x=getattr(v,label)
        admit(label,x,scope&enough&transfer,.20)
        admit(label+'_minor',x,scope&many&transfer&balanced,.20)
    admit('polar',v.marker,scope&footprint,.18)
    admit('ring_context',v.contact,scope&quality&concordant,.16)
    admit('four',v.marker,broad&footprint&concordant,.10)
    admit('two',v.body,small&footprint,.12)
    admit('contrast',v.sign,small&quality&concordant,.18)
    admit('priority',v.marker,scope&many&resistant&transfer,.25)
    admit('consensus',v.contact,scope&footprint&concordant,.18)
    admit('low',v.marker,scope&footprint&concordant,.04)
    admit('witness',v.sign,scope&footprint&concordant,.36)
    admit('evidence',v.contact,scope&many&concordant&transfer,.24)
    admit('context',v.marker,small&quality&concordant,.30)
    admit('equal',v.marker,scope&contrast&concordant&enough,.20)
    admit('broad',v.marker,broad&enough&transfer&concordant&contrast,.16)
    admit('history',v.past,scope&enough&transfer,.30)
    if not strict:
        good=(v.auc>.75)&(v.loss<.20)&(v.blocks>=5)
        reliable=(v.auc>.90)&(v.loss<.14)&(v.blocks>=6)
        admit('held',v.contact,scope&footprint&good,.17)
        admit('distinct',v.marker,scope&good&balanced&transfer&(v.expected<0.),.15)
        admit('trusted',v.sign,small&quality&reliable,.22)
        admit('coherent',v.contact,scope&good&enough&contrast&transfer,.20)
        admit('separable',v.sign,scope&reliable&enough&transfer,.20)
    return out
def nominees(base,proposals):
    i=np.arange(len(base))
    out={}
    for name,(values,mask)in proposals.items():
        j=np.where(mask,values,-1.e5).argmax(1)
        out[name]=promote(base,base[i,j+1],mask[i,j])
        eq(np.sort(base,1),np.sort(out[name],1))
    return out
def initial():
    folder=OUT/'retrospective/menus'
    old=read(check(folder/'lists.npz',BAL))
    new=read(check(folder/'frontier.npz',FRONT))
    eq(old['q'],new['q']);q=old['q']
    eq(q,np.flatnonzero(roster()['safe']))
    source=packets(q);eq(old['target'][:,0],source['ind'][q]);eq(old['target'][:,1],source['joint'][q])
    src=dict(ind=source['ind'][q],joint=source['joint'][q],count=new['ind_count'],observed=new['target'][:,1])
    return src,q
def issue(strict):
    d=full();which='strict'if strict else'disjoint'
    lig=lookup(which,d);entry=design(d,lig,strict)
    base,q=initial()
    folder=LOCATION/which/'offers'
    output={}
    for key,x in base.items():
        v=paired_score(d,x,q,entry)
        proposals=rules(v,strict)
        y=nominees(x,proposals)
        path=folder/(key+'.npz')
        npz(path,q=q,**{k:z^x for k,z in y.items()})
        output[key]=dict(path=sha(path),start=sig(x),scored=int(v.present.sum()),orders={k:sig(z)for k,z in y.items()})
        log(which,key,len(y),int(v.present.sum()),{k:int((x[:,0]!=y[k][:,0]).sum())for k in ('polar','four','ring_context','priority','consensus')})
    report(folder/'seal.json',dict(history=d.receipt,local=lig.hash,code=sha(Path(__file__)),trial=which,orders=output,
           original=BAL,frontier=FRONT))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--strict',action='store_true')
    issue(p.parse_args().strict)
