"""Materialize ranker proposals prior to all development score comparisons."""
from vault import *
import argparse
from scipy.special import expit,log_expit
from types import SimpleNamespace as NS
BASE='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
OTHER='34845527206269b4b2d7c821b20b15ca1a8f7e900c07fe64e9bba2cdc4b007d4'
CLEAN='69200b4fc83499fc3dea0a5e3d34fc36b659a83e2f0e3b0e688d1d3be6dc0841'
PANEL='23f4e3eb3c46443b9c0dc79bb5be5a588cefa0f182611768352a6192a260e902'
RESULTS=OUT/'corroboration'
def prior(mode,polar):
    z=roster();q=np.flatnonzero(z['safe']);axis=z['eligible']
    path=OUT/'retrospective/menus'
    x=read(check(path/'lists.npz',BASE))
    v=read(check(path/'frontier.npz',OTHER))
    for y in (x,v):eq(q,y['q']);eq(axis,y['axis'])
    group=dict(ind=x['target'][:,0],joint=x['target'][:,1],count=v['ind_count'],observed=v['target'][:,1])
    base=group[mode]
    if polar:
        fold=OUT/'retrospective/epitopes/local/strict/offers'
        u=file(fold/'seal.json')
        check(HERE/'site_operator22.py',u['code'])
        facts=u['orders'][mode]
        assert sig(base)==facts['start']
        base=base^read(check(fold/(mode+'.npz'),facts['path']),'centred_minor')['centred_minor']
        assert sig(base)==facts['orders']['centred_minor']
    checkorder(base,axis)
    return q,axis,base
def fetch(name):
    folder=ARCHIVE/('multiyear_'+name)
    info=folder/'run.json';card=file(info);check(HERE/'corroborate_fit22.py',card['source'])
    for k,h in card['basis'].items():check(HERE/k,h)
    z=roster();axis=z['eligible'];q=np.flatnonzero(z['safe'])
    panel=file(check(ARCHIVE/'multiyear_rkPanelA/material.json',PANEL))
    assert panel['input']==CLEAN==card['input']and card['database']==OBS
    cfg=card['parameters'];assert cfg['material']=='rkPanelA'
    mode,version=cfg['mode'],cfg['recipe'];res={}
    names=None
    for k in range(4):
        rows=np.flatnonzero(z['fold'][q]==k)
        root=folder/f'{mode}{k}_{version}'
        rec=file(check(root/'scores.json',card['scores'][str(k)]))
        proof=file(check(root/'inputs.json',rec['inputs']))
        assert proof['mode']==mode and proof['algorithm']==version and proof['k']==k
        assert proof['origin']==PANEL and proof['features']==panel['issued'][mode+str(k)]
        assert proof['held_labels']==0 and proof['labels']==OBS and proof['source']==card['source']
        if names is None:names=proof['parameters']
        assert names==proof['parameters']
        a=read(check(root/'predictions.npz',rec['forecast']))
        for key,h in rec['digests'].items():assert sig(a[key])==h
        eq(q[rows],a['q']);eq(axis,a['axis'])
        held=a.pop('q');a.pop('axis')
        assert proof['held']==sig(held)
        for field,h in rec['files'].items():
            note=file(check(root/(field+'.json'),h))
            assert note['input']==rec['inputs']and note['steps']>100
        for key,values in a.items():
            if key not in res:res[key]=np.empty((len(q),values.shape[1]),values.dtype)
            res[key][rows]=values
    assert all(np.isfinite(v).all()for v in res.values())
    assert np.isin(res['ids'],axis).all()and(np.diff(np.sort(res['ids'],axis=1),axis=1)>0).all()
    return NS(**res,q=q,axis=axis,mode=mode,labels=[name],certificates={name:sha(info)})
def ensemble(names):
    u=fetch(names[0])
    keys=['active','assay','sign','mass','ordinal','ap','preference','weak']
    for name in names[1:]:
        other=fetch(name)
        assert other.mode==u.mode
        eq(other.q,u.q);eq(other.ids,u.ids);eq(other.axis,u.axis)
        for k in keys:getattr(u,k)[:]+=getattr(other,k)
        u.labels+=other.labels;u.certificates.update(other.certificates)
    if len(names)>1:
        for k in keys:getattr(u,k)[:]/=len(names)
    return u
def scores(x):
    report=expit(x.assay);direct=expit(x.active);sign=expit(x.sign)
    measured=report*sign
    weak=.53*expit(x.weak)+.47*report*(1.-sign)
    mass=expit(x.mass)
    utility=.35*direct+.35*mass+.30*measured
    value=np.log(utility.clip(min=1.e-7))
    ap=.52*x.ap+.48*x.preference
    return dict(active=x.active,rank=x.ordinal,mass=x.mass,tested=x.assay,
            assay=measured,expected=utility,ap=x.ap,preference=x.preference,
            severity=value-.65*weak,concordance=.5*x.ordinal+.5*ap,
            fused=.40*value+.18*x.ordinal+.24*x.ap+.18*x.preference,
            contrast=.32*value+.18*x.ordinal+.16*x.ap+.34*x.preference-.45*weak),NS(
                report=report,direct=direct,weak=weak,sign=sign,utility=utility,positive=measured)
def issue(x,entry):
    rows=np.arange(len(x.ids));i=rows[:,None]
    source=x.ids
    inputs,post=scores(x)
    offered=entry[:,:,None]==source[:,None,:]
    inside=offered.any(2);claimed=offered.any(1)
    where=offered.argmax(2);position=np.where(claimed,offered.argmax(1),10)
    order=np.arange(10)
    def cast(v,empty=0.):return np.where(inside,v[i,where],empty)
    for key,value in inputs.items():
        yield 'pure_'+key,source[i,np.argsort(-value,axis=1,kind='stable')[:,:10]]
    # Score and order changes can be audited independently.
    def rerank(v,start):
        sequence=np.argsort(-np.where(inside,v,-np.inf)[:,start:],axis=1,kind='stable')+start
        slots=(inside[:,start:]).cumsum(1)-1
        candidate=entry[i,np.take_along_axis(sequence,slots.clip(min=0),axis=1)]
        result=entry.copy()
        result[:,start:]=np.where(inside[:,start:],candidate,entry[:,start:])
        return result
    for key in ('expected','fused','preference','rank','contrast'):
        merit=cast(inputs[key])
        if key=='expected':merit=np.log(merit.clip(min=.001))
        for start in (0,1):
            for mix in (.11,.30,.60):
                weight=merit*mix-np.log1p(order[None,:])
                yield 'order_%s_%d_%d'%(key,start,round(100*mix)),rerank(weight,start)
    for cost in (.0,.20,1.0):
        value=post.utility-cost*post.weak
        old=cast(value,10.)
        top=np.where(~claimed,value,-10.).argmax(1)
        rank=np.argsort(np.argsort(-value,axis=1,kind='stable'),axis=1,kind='stable')
        prob=post.utility[rows,top];risk=post.weak[rows,top]
        for start in (3,6):
            remove=np.argmin(old[:,start:]+.001/(1.+order[None,start:]),axis=1)+start
            advantage=value[rows,top]-old[rows,remove]
            for floor in (.01,.045,.13):
                use=(prob>floor)&(advantage>floor*.72)&(rank[rows,top]<8)&(risk<.10 if cost>.0 else True)
                out=entry.copy();out[rows[use],remove[use]]=source[rows[use],top[use]]
                yield 'admit_%d_%d_%d'%(round(100*cost),start,round(1000*floor)),out
                if start==3 and floor==.045:
                    shifted=np.where(use[:,None]&(order[None,:]>=3)&(order[None,:]<=remove[:,None]),
                                      entry[:,np.maximum(order-1,0)],entry)
                    shifted[use,3]=source[rows[use],top[use]]
                    yield 'promote_%d'%round(100*cost),shifted
        for tune in (.04,.10,.18):
            selected=(~claimed)&(post.utility>tune)&(post.sign>.40)&(post.weak<.07)
            admissions=np.argsort(-np.where(selected,value,-np.inf),axis=1,kind='stable')[:,:3]
            rejected=np.argsort(old[:,4:]+.003/(1.+order[None,4:]),axis=1,kind='stable')[:,:3]+4
            out=entry.copy()
            for j in range(3):
                row=admissions[:,j];slot=rejected[:,j]
                use=selected[rows,row]&(value[rows,row]>old[rows,slot]+tune*.40)
                out[rows[use],slot[use]]=source[rows[use],row[use]]
            yield 'several_%d_%d'%(round(100*cost),round(100*tune)),out
    # Challenge the leader only when it and the rival both have evidence.
    score=inputs['fused'];compared=score-score[i,where[:,0,None]]
    delta=lambda a:a-a[i,where[:,:1]]
    test=delta(post.report);positive=delta(post.utility);conditional=delta(post.sign)
    active=delta(x.active);better=delta(x.ap);calibrated=delta(x.preference)
    weak=delta(post.weak)
    def challenge(v,good):
        good=good&(position>0)&inside[:,:1]
        index=np.where(good,v,-np.inf).argmax(1)
        switch=good[rows,index];slot=position[rows,index]
        out=entry.copy()
        size=np.minimum(slot,9)
        use=switch[:,None]&(order[None,:]>0)&(order[None,:]<=size[:,None])
        out[:,1:]=np.where(use[:,1:],entry[:,:9],entry[:,1:])
        out[switch,0]=source[rows[switch],index[switch]]
        return out
    for floor in (.07,.16,.27,.40):
        margin=positive>floor;trusted=(active>0.)&(better>0.)&(calibrated>0.)
        veto=weak<.02
        supported=(test>0.)&(post.sign>.4)
        polar=(conditional>.15)&(test>-.08)&(weak<-.04)&(calibrated>.18)
        nearby=position<4
        variants=dict(close=margin&trusted&nearby&veto,
              free=margin&trusted&supported,gated=margin&trusted&veto&(conditional>0.),
              report=margin&supported&veto&nearby,
              singlet=margin&polar&nearby,dispute=margin&polar,
              unanimous=margin&trusted&supported&veto&(conditional>0.)&(position<3))
        for name,mask in variants.items():
            yield 'challenge_%s_%d'%(name,round(100*floor)),challenge(compared,mask)
def launch(tag,models,mode,polar):
    x=ensemble(models)
    q,axis,entry=prior(mode,polar);eq(q,x.q);eq(axis,x.axis)
    assert (mode in ('joint','observed'))==(x.mode=='joint')
    home=RESULTS/'ledger'/tag
    values={};digests={}
    for key,v in issue(x,entry):
        checkorder(v,axis);assert key not in values
        digests[key]=sig(v);values[key]=entry^v
    path=home/'delta.npz';npz(path,q=q,**values)
    manifest=dict(owner=mode,claim=polar,entry=sig(entry),digests=digests,forecast=sha(path),
        sources=x.certificates,roles=PANEL,proof=sha(Path(__file__)),axis=sig(axis))
    report(home/'issued.json',manifest)
    log(tag,len(digests),path.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('mode',choices=['ind','joint','count','observed'])
    p.add_argument('models',nargs='+');p.add_argument('--polar',action='store_true')
    a=p.parse_args();launch(a.tag,a.models,a.mode,a.polar)
