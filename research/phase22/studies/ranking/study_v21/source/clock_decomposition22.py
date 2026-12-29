"""Exact AP contributions, measured turnover and subgroup effects by calendar arm.

A recovered active contributes its new precision at rank divided by the
query's entire active count. A dropped active contributes the negative old
value. Every retained active contributes new minus old credit, including
any benefit from different positives ahead. These terms sum to the observed
AP change without requiring a counterfactual ordering assumption.
"""
import csv
from clock_guard22 import *
from readout import Audit,paired
PIN='f334ab35fc13ef46259936cf835e5c1c151cffea986f226a25b1339495168eff'
NAME=TARGET/'mechanism'
PAIRS=[('message','prior'),('message','product'),('message','safeguard'),('message','far'),
       ('near_limited','both_limited'),('both_limited','product'),('near_weak','both_weak'),
       ('both_weak','safeguard'),('direct','message')]
def issue(study,h,q):
    doc=file(check(TARGET/'forecasts.json',PIN))['issued'][study]
    original=read(check(TARGET/(study+'.npz'),doc['packet']))
    for k,v in original.items():assert sig(v)==doc['orders'][k]
    s=file(check(SCOPE/(study+'_registered.json'),PINS[study]))
    names={'near_limited':'full_product_limited','both_limited':'union_product_limited',
           'near_weak':'full_safeguard_limited','both_weak':'union_safeguard_limited',
           'direct':'direct','host':'message','isolated':'far'}
    raw=read(check(SCOPE/(study+'_issued.npz'),doc['registration']),*names.values())
    axis=h.roster['eligible'];assert sig(axis)==s['receiver']['axis']
    for key,val in names.items():
        assert sig(raw[val])==s['issuance']['columns'][val]
        original[key]=axis[raw[val]]
    eq(original['isolated'],original['far']);eq(original['host'],original['message'])
    eq(original['direct'],original['solo'])
    assert sig(q)==doc['identity']
    return original
def records(h,q,roles,orders):
    nodes={}
    for key,x in orders.items():
        v=h.flags(x,q)
        address=q[:,None].astype('i8')*P+x
        a,w=[np.isin(address,y)for y in h.acc]
        cs=a.cumsum(1)
        value=a*cs/np.arange(1,11)/np.maximum(1,h.yes[q])[:,None]
        assert np.max(np.abs(value.sum(1)-v['map10']))<1.e-11
        marked=np.zeros_like(x,'i2')
        for j,k in enumerate(('direct','message','far')):
            marked+=((x[:,:,None]==orders[k][:,None,:]).any(2).astype('i2')<<j)
        nodes[key]=NS(q=q,v=v,a=a,w=w,x=x,marked=marked,value=value)
    return nodes
def assemble():
    h=Audit();q=np.flatnonzero(h.roster['safe']);y=h.pos[q];g=h.groups[q];roles=h.fold[q]
    side=[];parts=[];leader=[];attribution=[]
    for case in PINS:
        orders=issue(case,h,q)
        nodes=records(h,q,roles,orders)
        host=nodes['message'];far=nodes['far'];direct=nodes['direct']
        controls={'all':np.ones(len(q),bool),'same':host.x[:,0]==far.x[:,0],
            'different':host.x[:,0]!=far.x[:,0],
            'three':(host.x[:,0]!=far.x[:,0])&(direct.x[:,0]!=host.x[:,0])&(direct.x[:,0]!=far.x[:,0]),
            'nearest_agrees':(host.x[:,0]!=far.x[:,0])&(direct.x[:,0]==host.x[:,0]),
            'far_agrees':(host.x[:,0]!=far.x[:,0])&(direct.x[:,0]==far.x[:,0]),
            'two_change':(host.x[:,0]==far.x[:,0])&(direct.x[:,0]!=host.x[:,0]),
            'outside':~np.isin(g,[2,7,27,78]),'low':h.sim[q]<.5,'many':h.yes[q]>1}
        for a,b in PAIRS:
            first=nodes[a];last=nodes[b]
            match=first.x[:,:,None]==last.x[:,None,:]
            left=match.any(2);right=match.any(1)
            keep=(last.value*right-first.value*left).sum(1)
            add=(last.value*~right).sum(1);remove=(first.value*~left).sum(1)
            delta=last.v['map10']-first.v['map10']
            assert np.max(np.abs(keep+add-remove-delta))<1.e-11
            tag=dict(study=case,first=a,last=b)
            for k,mask in controls.items():
                sub=y&mask;active=last.a[:,0].astype(int)-first.a[:,0]
                u=paired(delta[sub],g[sub])
                side.append(dict(**tag,partition=k,queries=int(mask.sum()),positives=int(sub.sum()),
                     first_map=first.v['map10'][sub].mean(),last_map=last.v['map10'][sub].mean(),
                     **{key:u.get(key,'NA')for key in ('delta','lo','hi','groups','up','down','minusthree')},
                     retained=keep[sub].mean(),entered=add[sub].mean(),left=remove[sub].mean(),
                     first_gain=int((active[mask]>0).sum()),first_loss=int((active[mask]<0).sum()),
                     active_delta=int((last.v['a10']-first.v['a10'])[mask].sum()),
                     weak_delta=int((last.v['w10']-first.v['w10'])[mask].sum()),
                     sets_changed=int((~left[mask]).any(1).sum())))
            for direction,z,other,shared in [('incoming',last,first,right),('outgoing',first,last,left)]:
                f=dict(**tag,move=direction)
                changed=z.x[:,0]!=other.x[:,0]
                for entry,c in [('own',direct),('near',host),('far',far),('other',None)]:
                    if c is None:
                        mask=changed&~((z.x[:,0]==direct.x[:,0])|(z.x[:,0]==host.x[:,0])|(z.x[:,0]==far.x[:,0]))
                    else:mask=changed&(z.x[:,0]==c.x[:,0])
                    leader.append(dict(**f,also_first=entry,rows=mask.sum(),active=z.a[mask,0].sum(),weak=z.w[mask,0].sum()))
                for k in range(8):
                    c=(~shared)&(z.marked==k)
                    row=dict(**f,original=''.join(t for bit,t in enumerate(('D','N','F'))if k&(1<<bit))or'none',
                         contacts=c.sum(),active=z.a[c].sum(),weak=z.w[c].sum(),ap=z.value[c].sum()/y.sum())
                    attribution.append(row)
                for typ,names in [('support',h.support),('family',h.family)]:
                    for k in np.unique(names):
                        c=(names[z.x]==k)&~shared
                        parts.append(dict(**f,annotation=typ,key=k,contacts=c.sum(),active=z.a[c].sum(),
                            weak=z.w[c].sum(),ap=z.value[c].sum()/y.sum()))
    NAME.mkdir(exist_ok=True,parents=True)
    roster={}
    for key,data in [('parts',parts),('subgroup',side),('attribution',attribution),('leaders',leader)]:
        p=NAME/(key+'.tsv')
        with p.open('x',newline='',encoding='utf8')as b:
            w=csv.DictWriter(b,fieldnames=data[0],delimiter='\t',lineterminator='\n')
            w.writeheader();w.writerows(data)
        roster[key]=dict(rows=len(data),digest=sha(p))
    doc=NAME/'index.json'
    report(doc,dict(analysis=sha(Path(__file__)),inputs=PINS,earlier=PIN,cohort=BANK,
      explanation='All active denominators include missed actives. Exact identity per query. Original attribution uses D receiver, N fixed Joint, F under .5 peer. Leader matches overlap.',
      tables=roster))
    log('file',sha(doc))
if __name__=='__main__':assemble()
