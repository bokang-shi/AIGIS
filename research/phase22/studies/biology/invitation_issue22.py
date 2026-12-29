"""Single admission to a protected list, with historical and head-to-head controls."""
from first_issue22 import h,sha,MODES,baseline,ROOT,HERE
from early_issue22 import EXPERT
import sys
import numpy as np
from scipy.special import expit
from types import SimpleNamespace as Box


def collect(mode,meta):
    q=np.delete(np.arange(h.N),15874)
    x=baseline(mode)[q]
    scores={};states={}
    for fit in ('normal','swap','without','family'):
        selected=[(k,r)for k,r in meta['forecasts'].items()if r['mode']==mode and r['setting']==fit]
        (key,record),=selected
        base=h.OUT.parent/'results/ranking/prospect'/key
        stamp=h.file(h.check(base/'issued.json',record['fit']))
        assert not stamp['labels'] and stamp['mode']==mode and stamp['setting']==fit
        v=h.read(h.check(base/'issued.npz',stamp['packet']))
        h.eq(q,v['q'])
        if not scores:slate=v['ids']
        h.eq(slate,v['ids'])
        shapes=[]
        i,j=np.triu_indices(8,1)
        for k in ('choice','opposed','moment','forest'):
            m=np.zeros((len(q),8,8),'f')
            m[:,i,j]=v[k];m[:,j,i]=-v[k]
            shapes.append(m.sum(2)/7.)
        a,b,c,d=shapes
        states[fit]=np.stack(shapes)
        scores[fit]=.05*np.tanh(a/2)+.02*np.tanh(b/2)+.465*(c+d)
    # Use the exact earlier model packets and retain only the forecast axes.
    proof=h.file(h.check(ROOT/'firstA/issued.json',meta['prior']))
    vsets=[]
    for name,tag in zip(EXPERT[mode][:4],['full','rare','sharp','stable']):
        root=h.ARCHIVE/('multiyear_rkCorro'+name)
        manifest=h.file(h.check(root/'run.json',proof['inputs'][mode+'_'+tag]))
        data=[]
        for k in range(4):
            d=root/(mode+str(k)+'_'+tag)
            rec=h.file(h.check(d/'scores.json',manifest['scores'][str(k)]))
            u=h.read(h.check(d/'predictions.npz',rec['forecast']),'q','ids','assay','weak','sign','active','mass')
            data.append(u)
        concat=lambda k:np.concatenate([z[k]for z in data],axis=0)
        idx=concat('q').argsort()
        h.eq(concat('q')[idx],q)
        panel=concat('ids')[idx]
        if vsets:h.eq(original,panel)
        else:original=panel
        report,weak,sign,active,mass=[expit(concat(k)[idx])for k in ['assay','weak','sign','active','mass']]
        risk=.53*weak+.47*report*(1.-sign)
        benefit=.35*active+.35*mass+.30*report*sign
        vsets.append(np.stack([risk,benefit,report,sign]))
    raw=np.stack(vsets)
    old=x[:,:,None]==original[:,None,:]
    new=slate[:,:,None]==original[:,None,:]
    assert np.all(new.sum(2)==1)
    unclaimed=~(slate[:,:,None]==x[:,None,:]).any(2)
    return Box(q=q,x=x,proposals=slate,states=states,scores=scores,oid=old.argmax(2),nid=new.argmax(2),
               old=old.any(2),unclaimed=unclaimed,raw=raw)


def candidates(z):
    # Upstream forecasts are the same in all comparisons of relative evidence.
    idx=np.arange(len(z.q))[:,None]
    mean=z.raw.mean(0);spread=z.raw.std(0)
    threat,good,reported,sign=mean
    advantage=good-.40*spread[1]
    resident=good+.40*spread[1]
    increase=threat+.35*spread[0]
    reliable=threat-.35*spread[0]
    legal=z.old&(np.arange(10)>=3)
    eye=z.nid
    newA=advantage[idx,eye];newR=increase[idx,eye]
    oldA=resident[idx,z.oid];oldR=reliable[idx,z.oid]
    c,o,m,f=z.states['normal']
    cases={'plain':np.zeros_like(c),'signed':.25*np.tanh(o/2.),
           'margin':.5*(m+f),'full':z.scores['normal'],'swap':z.scores['swap'],
           'without':z.scores['without'],'size':z.scores['family']}
    for tag,affinity in cases.items():
        for price in (.0,.10,.35):
            # Full width proposals compete against the same incumbent floor.
            losing=np.argmin(np.where(legal,oldA-price*oldR+.00035*(9.-np.arange(10)),np.inf),axis=1)
            score=newA-price*newR+.17*affinity
            winning=np.argmax(np.where(z.unclaimed,score,-np.inf),1)
            i=np.arange(len(losing))
            u=z.oid[i,losing];v=z.nid[i,winning]
            advantageA=newA[i,winning]-oldA[i,losing]
            confidence=good[i,v]
            riskDrop=oldR[i,losing]-newR[i,winning]
            odds=sign[i,v]-sign[i,u]
            active=advantageA+price*riskDrop+.17*affinity[i,winning]
            viable=legal[i,losing]&z.unclaimed[i,winning]
            rules={'risk':(riskDrop>.15)&(advantageA>=-.003),
                   'risk2':(riskDrop>.25)&(advantageA>=-.01),
                   'strict':(riskDrop>=0.)&(advantageA>=.003),
                   'rescue':(confidence>.025)&(odds>.13)&(newR[i,winning]<.09),
                   'margin':(advantageA>.015)&(newR[i,winning]<.09),
                   'yield':(confidence>.035)&(advantageA>0),
                   'evidence':(reported[i,v]>=reported[i,u])&(odds>.12)&(riskDrop>0),
                   'protected':(confidence>.015)&(odds>0)&(advantageA>.004)&(riskDrop>0)}
            for option,mask in rules.items():
                ok=viable&mask&(active>0)
                yield f'{tag}_{round(price*100):02d}_{option}',i[ok],losing[ok],z.proposals[i[ok],winning[ok]]


def main(dest,source):
    dest.mkdir(parents=True,exist_ok=False)
    proof=h.file(source/'sealed.json')
    assert not proof['labels'] and len(proof['forecasts'])==8
    receipts={}
    for mode in MODES:
        z=collect(mode,proof)
        batch={}
        for name,rows,rank,target in candidates(z):
            assert (rank>=3).all()and (~(z.x[rows]==target[:,None]).any(1)).all()
            assert len(rows)==len(np.unique(rows))
            batch[name]=np.stack([z.q[rows],rank,target],1).astype('i4')
        assert len(batch)==168
        p=dest/(mode+'.npz')
        h.npz(p,**batch)
        receipts[mode]=dict(actions=sha(p),before=h.sig(baseline(mode)),rows=len(batch),
                             with_new=int(z.unclaimed.any(1).sum()),possible=int(z.unclaimed.sum()))
        print(mode,receipts[mode],flush=True)
    h.report(dest/'locked.json',dict(source=sha(source/'sealed.json'),labels=False,script=sha(__file__),
             plan=sha(HERE/'INVITATIONS.md'),receipts=receipts))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum() and sys.argv[2].isalnum()
    main(ROOT/sys.argv[1],ROOT/sys.argv[2])
