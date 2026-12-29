"""Signed ranking inputs for the first-study transfer.

Read archived admissions and return only predictions made before displaying
the observed experimental addresses. A private-mode query never consults
a partner from the supplied library.
"""
from vault import *
from scipy.special import expit,log_expit
from types import SimpleNamespace as NS
import argparse
STUDY=OUT/'retrospective/multiyear'
REGISTER='35733225af1bd55e0e3426ef9f975dbbbdc706de91362c87db5240e9f6bd99b6'
SLATE='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
GUARD='682b26fcf01b1187afea0ade5b05516b8a7e8ce348afae4a406e98e0e0569b28'
def menus():
    m=read(check(OUT/'retrospective/menus/lists.npz',SLATE))
    d=roster()
    eq(m['axis'],d['eligible']);eq(m['q'],np.flatnonzero(d['safe']));eq(m['fold'],d['fold'][m['q']])
    for i in (0,1):checkorder(m['target'][:,i],m['axis'])
    return NS(**m)
def identify(s,d,m):
    assert d['molecules']==440759 and d['events']==690642 and d['guard']==GUARD
    assert d['queries']==sig(m.q) and d['eligible']==sig(m.axis)
    assert d['first']==2012 and d['last']==2023
    assert set(s)=={str(i)for i in range(2012,2025)}
    check(OUT/'retrospective/inspection/expanded_audit.json',GUARD)
def tree(name,m):
    loc=ARCHIVE/('multiyear_'+name)
    p=loc/'forecast.json';r=file(p);check(HERE/'prospect_duel22.py',r['source'])
    cfg=file(check(loc/'inputs.json',r['script']))
    assert cfg['program']==r['source']and cfg['input']==REGISTER
    check(HERE/'prospect_social22.py',cfg['engine'])
    identify(cfg['cohorts'],cfg['calendar'],m)
    for link in cfg['cohorts'].values():
        assert link['protocol']['config']==cfg['policy']
        assert link['protocol']['code']==r['source']
    setting=cfg['policy']
    assert setting['name']==r['name']and setting['stop']<=2023
    assert bool(r['validated'])==(setting['stop']<2023)
    records={}
    for field,h in r['models'].items():
        z=file(check(loc/(field+'.json'),h))
        assert z['mode']==field and z['origin']==r['script']and z['iterations']==setting['iterations']
        records[field]=z
    data=read(check(loc/'final.npz',r['archive']))
    for k,v in data.items():assert sig(v)==r['maps'][k]
    eq(data['q'],m.q);eq(data['axis'],m.axis)
    assert r['keys']==['conditional','versus','observed','direct']
    z=data['scores'];n=len(z)
    assert z.shape==(n,16,4)and np.isfinite(z).all()
    ids=data['ids'];t=ids[ids>=0]
    assert (ids[:,0]>=0).all()and np.isin(t,m.axis).all()
    sorted_=np.sort(ids,axis=1);assert ((np.diff(sorted_,axis=1)!=0)|(sorted_[:,1:]<0)).all()
    y=NS(name=name,kind='trees',q=m.q,axis=m.axis,condition=r['name'],joint=setting['joint'],
         cards=dict(source=sha(p),program=r['source'],features=r['script'],outputs=r['archive'],
            diagnostic=r['validated'],parameters=setting,trained=records,release=r['release'],job=r['job']),
         ids=ids,anchor=ids[:,0],controls=None)
    for k,x in zip(r['keys'],np.moveaxis(z,2,0)):
        setattr(y,k,x.astype('f8'))
        assert sig(x)==r['outputs']['2024'][k]
    y.logp=np.logaddexp(log_expit(y.direct),log_expit(y.observed)+log_expit(y.conditional))-np.log(2.)
    y.pair=.58*(y.logp-y.logp[:,:1])+.42*y.versus
    y.ordered=dict(zip(r['rules'],np.moveaxis(data['order'],1,0)))
    assert sum((v[:,9]<0).sum()for v in y.ordered.values())==r['short']
    return y
def neural(name,m):
    loc=ARCHIVE/('multiyear_'+name);p=loc/'forecast.json';r=file(p)
    state=file(check(loc/'sealed.json',r['model']))
    cfg=state['conditions']
    for k,h in cfg['files'].items():check(HERE/k,h)
    assignment=cfg['model']
    graph='prospect_joint22.py'in cfg['files']
    check(HERE/('prospect_forecast22.py'if graph else'prospect_apply22.py'),r['source'])
    if graph:assert cfg['inputs']['evidence']==REGISTER
    identify(cfg['inputs']['cohorts'],cfg['inputs']['control'],m)
    assert assignment['name']==name and assignment['last']<=2023 and len(state['training'])==assignment['epochs']
    assert r['inputs']==SLATE and sig(m.target)==r['controls']
    data=read(check(loc/'final.npz',r['archive']),'q','axis','order','shortlist','nominees','controls')
    for k,v in data.items():assert sig(v)==r['tables'][k]
    eq(data['q'],m.q);eq(data['axis'],m.axis)
    ids=data['shortlist'];assert ids.shape==(len(m.q),24)and np.isin(ids,m.axis).all()
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    decision=assignment['net'].get('scope','network'if graph else'private')
    y=NS(name=name,kind='neural',q=m.q,axis=m.axis,condition=name,joint=decision!='private',
         cards=dict(source=sha(p),program=r['source'],outputs=r['archive'],trained=state['weights'],job=state['job'],
                    diagnostic=r['diagnostics'],parameters=assignment,release=state['release']),
         ids=ids,anchor=ids[:,0],controls=data['controls'].astype('f8'))
    assert np.isfinite(data['nominees']).all()and np.isfinite(y.controls).all()
    y.observed,y.direct,y.conditional,y.potency,y.rank=np.moveaxis(data['nominees'].astype('f8'),2,0)
    y.logp=np.logaddexp(log_expit(y.direct),log_expit(y.observed)+log_expit(y.conditional))-np.log(2.)
    diff=y.logp-y.logp[:,:1]
    y.versus=y.rank-y.rank[:,:1]
    y.pair=.6*diff+.4*y.versus
    y.ordered=dict(zip(r['heads'],np.moveaxis(data['order'],1,0)))
    return y
def model(name,m):
    return (tree if name.startswith('rkDuel')else neural)(name,m)
def ranked(head,ids):
    return take(ids,np.argsort(-np.where(ids>=0,head,-np.inf),1,kind='stable'))
def fill(ids,base,size=10):
    assert len(ids)==len(base)
    if ids.shape[1]>=size and np.all(ids[:,:size]>=0):return ids[:,:size].copy()
    out=np.full((len(ids),size),-1,base.dtype)
    count=np.zeros(len(ids),'i4')
    for t in np.column_stack([ids,base]).T:
        valid=(t>=0)&(count<size)&(out!=t[:,None]).all(1)
        out[valid,count[valid]]=t[valid];count[valid]+=1
    assert (count==size).all()
    return out
def levels(x,base,i):
    support=x.ids[:,:,None]==base[:,None,:]
    have=support.any(1)
    r=support.argmax(1)
    def aligned(value,missing):return np.where(have,take(value,r),missing)
    eligible=x.ids>=0
    max_=np.max(np.where(eligible,x.logp,-np.inf),axis=1)
    norm=np.sum(np.where(eligible,np.exp(x.logp-max_[:,None]),0.),axis=1)
    relative=np.where(eligible,np.exp(x.logp-max_[:,None])/norm[:,None],0.)
    # The graph and retrospective trees produce accuracy logits. Predictions
    # unavailable under a sparse model must remain unavailable rather than
    # inheriting low signs that would force an unintended demotion.
    p=aligned(x.logp,-40.);l=aligned(x.conditional,0.);u=aligned(x.pair,-20.)
    if x.controls is not None:
        report,positive,conditional,dose,rank=x.controls[:,i].transpose(2,0,1)
        p=np.logaddexp(log_expit(positive),log_expit(report)+log_expit(conditional))-np.log(2.)
        have[:]=True;l=conditional
        u=.6*(p-x.logp[:,:1])+.4*(rank-x.rank[:,:1])
    y=np.where(eligible,x.pair,-1.e4)
    index=np.argmax(y,axis=1);z=np.arange(len(base));key=z,index
    target=x.ids[key];leader=target!=base[:,0]
    slot0=(target[:,None]==base)
    present=slot0.any(1);slot=np.where(present,slot0.argmax(1),10)
    return NS(p=p,l=l,u=u,available=have,relative=relative,appears=support.any(2),
        winner=target,delta=x.logp[key]-p[:,0],challenge=x.pair[key]-u[:,0],
        active=np.exp(x.logp[key]),sign=x.conditional[key],density=relative[key],
        known=present,position=slot,changed=leader,lead_is_local=have[:,0])
def challenge(base,winner,mask,rank=0):
    result=base.copy()
    if not mask.any():return result
    a=base[mask];v=winner[mask]
    pos=(a==v[:,None])
    assert not pos[:,:rank].any()
    move=np.where(pos.any(1),pos.argmax(1),a.shape[1]-1)
    j=np.arange(a.shape[1])
    i=j[None]-((j[None]>rank)&(j[None]<=move[:,None]))
    a=take(a,i);a[:,rank]=v;result[mask]=a
    return result
def redistribute(x,base,m,i):
    v=levels(x,base,i)
    for name,ids in x.ordered.items():
        yield 'issue_'+name,fill(ids,base)
    margin=np.minimum(v.delta,v.challenge)
    strong=(v.active>.38)&(v.sign>-.25)
    both=(v.changed&v.lead_is_local&v.known)&strong
    for threshold in (.6,1.5,2.8,4.):
        title='%02d'%int(threshold*10)
        mask=both&(margin>threshold)
        yield 'leader_'+title,challenge(base,v.winner,mask)
        stable=mask&(v.l[:,0]<.35)&(v.sign>v.l[:,0]+1.)
        yield 'contrast_'+title,challenge(base,v.winner,stable)
        passed=(v.active>.60)&(v.density>.62)&(v.sign>.9)
        yield 'consensus_'+title,challenge(base,v.winner,(v.changed&v.lead_is_local&passed&(margin>threshold)))
        natural=v.changed&v.known&(v.position<=3)&strong&(v.challenge>threshold)&(v.delta>threshold*.5)
        yield 'pressure_'+title,challenge(base,v.winner,natural)
    unknown=v.changed&~v.known
    for amount in (.08,.20,.40):
        name='%02d'%int(amount*100)
        advisory=unknown&(v.active>amount)&(v.density>.27)&(v.sign>.35)
        yield 'lead_rescue_'+name,challenge(base,v.winner,advisory,6)
        score=np.where((x.ids>=0)&~v.appears,x.logp+.27*log_expit(x.conditional),-np.inf)
        rk=score.argmax(1);n=np.arange(len(base));target=x.ids[n,rk]
        eligible=(score[n,rk]>np.log(amount))&(x.conditional[n,rk]>.3)
        yield 'tail_'+name,challenge(base,target,eligible,9)
        yield 'depth_'+name,challenge(base,target,eligible&(x.logp[n,rk]>.95+v.p[:,6]),6)
    for top in [1,3,5]:
        for effect in [.12,.33,.65]:
            rank=np.arange(10)
            signal=np.clip(v.p-v.p[:,:1],-4.,4.)+.21*np.clip(v.l,-2.,2.)
            score=-np.log1p(rank)+effect*np.where(v.available,signal+2.,0.)
            score[:,:top]=50.-rank[:top]
            yield 'exchange_%d_%02d'%(top,int(effect*100)),take(base,order(score))
def save(name):
    study=STUDY/name
    m=menus();x=model(name,m)
    records={}
    for i,key in enumerate(('ind','joint')):
        if i==0 and x.joint:continue
        base=m.target[:,i]
        distinct={};rules={}
        for name0,new in redistribute(x,base,m,i):
            checkorder(new,m.axis)
            h=sig(new);rules[name0]=h
            if h not in distinct:distinct[h]=new^base
        dest=study/(key+'.npz')
        npz(dest,**distinct)
        records[key]=dict(base=sig(base),hashes=rules,outputs=sha(dest),short={a:int((b[:,9]<0).sum())for a,b in x.ordered.items()})
        print(name,key,len(rules),len(distinct),dest.stat().st_size)
    report(study/'issued.json',dict(source=sha(Path(__file__)),study=name,inputs=x.cards,orders=records,incumbent=SLATE))
if __name__=='__main__':
    z=argparse.ArgumentParser();z.add_argument('models',nargs='+')
    for name in z.parse_args().models:save(name)
