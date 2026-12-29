"""Issue original-catalogue sign, absolute and list-exchange estimates without grading."""
from pathlib import Path
import os,sys,time,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit,log_expit
from signal22 import BASE,MODELS,KEYS,LABELS,SCHEDULE,source,T,N,THREADS
from io22 import HOME,load,save,sha,note,signed,log
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'joint'))
from crossed22 import top
FRONTIER='34845527206269b4b2d7c821b20b15ca1a8f7e900c07fe64e9bba2cdc4b007d4'
BALANCED='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
def anchors():
    folder=HOME/'inputs/ranking'
    a=load(folder/'lists.npz',BALANCED,['q','axis','fold','target'])
    z=load(folder/'frontier.npz',FRONTIER,['q','axis','fold','target','ind_count','methods','inputs'])
    for k in ('q','fold','axis'):np.testing.assert_array_equal(a[k],z[k])
    assert z['target'].shape==a['target'].shape==(N,2,10)and len(a['axis'])==T
    np.testing.assert_array_equal(a['q'],np.delete(np.arange(18324),15874))
    assert z['inputs'][0]==BALANCED and 'count'in z['methods'][2] and 'shuffled'in z['methods'][0]
    close={}
    for i,tag in enumerate(['ind','joint']):
        back=a['target'][:,i];recent=z['ind_count']if i==0 else z['target'][:,1]
        np.testing.assert_array_equal(np.sort(back,1),np.sort(recent,1))
        assert int((back[:,0]!=recent[:,0]).sum())==(0,27)[i]
        assert (np.diff(np.sort(back,1),axis=1)>0).all()
        close[tag+'__original']=back;close[tag+'__latest']=recent
    return close,a['q'],a['axis'],a['fold']
def field(index,q,axis,fold):
    tag=f'bS{index:02d}'
    d=BASE/tag;p=d/'verified.json';stamp=sha(p);rec=signed(p,stamp)
    cfg=rec['setup']
    assert cfg['plan']==sha(SCHEDULE)and cfg['code']==sha(Path(__file__).with_name('signal22.py'))
    assert not rec['labels']and cfg['source']==source(index)and cfg['graph']==KEYS[index]
    info=cfg['source'];file=BASE/info['unit']/'issued.npz'
    z=load(file,info['scores'])
    for a,b in [(z['q'],q),(z['eligible'],axis),(z['fold'],fold)]:np.testing.assert_array_equal(a,b)
    v=np.full((len(LABELS),N,T),np.nan,'f2')
    models=[]
    for k in range(4):
        s=d/f'fold{k}.json'
        m=signed(s,rec['roles'][str(k)])
        assert m['role']==k and m['setup']==cfg and not m['labels']
        packet=load(s.with_suffix('.npz'),m['packet'])
        np.testing.assert_array_equal(packet['q'],q[fold==k]);np.testing.assert_array_equal(packet['axis'],axis)
        assert tuple(packet['methods'])==LABELS
        v[:,fold==k,:]=packet['scores'].transpose(2,0,1)
        for name in LABELS:
            spec=m['models'][name]
            assert sha(MODELS/tag/f'fold{k}'/(name+'.txt'))==spec['hash']
            models.append(dict(role=k,model=name,rows=spec['rows'],rounds=spec['rounds'],hash=spec['hash']))
    assert np.isfinite(v).all()
    return (dict(zip(LABELS,v)),z['raw']),dict(stamp=stamp,models=models,configuration=cfg)
def policies(heads,raw):
    # Evidence scores (not calibrated probabilities). Sum logs in float32.
    v={k:h.astype('f')for k,h in heads.items()}
    r=raw.astype('f');w=log_expit(v['weak'])
    seen=log_expit(v['observed']);hit=log_expit(r)
    vote=.4*v['conditional']+.35*v['duel']+.25*v['crossed']
    rel=log_expit(vote)
    amount=log_expit(v['yield'])
    agree=np.minimum(hit,seen+rel)
    for key,h in [('active',r),('retrieval',seen),('conditional',v['conditional']),('paired',v['duel']),
                  ('crossed',v['crossed']),('per_active',amount),('product',seen+rel),
                  ('smoothed',.4*hit+.25*amount+.35*(seen+rel)),
                  ('selective',.45*hit+.35*amount+.20*seen+.82*rel),
                  ('odds',hit+.3*rel-.26*w),('reported_sign',seen+.6*vote.clip(-5.,4.)),
                  ('low_weak',hit-2.*expit(v['weak'])+.34*rel),
                  ('assured',agree+.27*rel),('reversal',.4*amount+.60*hit+.33*vote),
                  ('conditional_floor',hit+.52*rel)]:
        assert h.shape==(N,T)and np.isfinite(h).all()
        yield key,h

def swaps(utility,base,axis,label):
    # All comparisons here are head-to-head. No archives can nominate a
    # challenger other than through its actual 2,117-way forecast.
    ii=np.arange(N);idx=np.searchsorted(axis,base)
    np.testing.assert_array_equal(axis[idx],base)
    home=np.take_along_axis(utility,idx,1)
    best=utility.argmax(1)
    copy=utility.copy()
    copy[ii[:,None],idx]=-np.inf
    runner=copy.argmax(1)
    raw=utility[ii,runner]
    chance=np.argmax(home,axis=1)
    diff=home[ii,chance]-home[:,0]
    # Reserve the earliest ranks and allow one replacement at a time.
    for n,charge in [(3,2.2),(6,1.3),(8,.45)]:
        tail=home[:,n:]+.38*np.arange(10-n,0,-1)
        k=n+tail.argmin(1)
        eligible=(raw-home[ii,k]>charge)&(raw>home[:,n:].max(1)-1.7)
        target=base.copy()
        target[ii[eligible],k[eligible]]=axis[runner[eligible]]
        yield label+'_replace'+str(n),target
    for gap in (1.9,3.2):
        flip=(diff>gap)&(chance>=1)&(chance<=3)&(best==idx[ii,chance])
        target=base.copy()
        target[flip,0]=base[ii[flip],chance[flip]]
        target[ii[flip],chance[flip]]=base[flip,0]
        yield label+'_promote'+str(gap),target
    for amort in (1.2,2.8):
        # Change the relative order after rank 1. Stronger rank penalties
        # require more independent evidence to promote a distant alternative.
        priority=home[:,1:]-amort*np.arange(9)
        target=base.copy()
        target[:,1:]=np.take_along_axis(base[:,1:],np.argsort(-priority,axis=1,kind='stable'),1)
        yield label+'_order'+str(amort),target
def work(index,unit):
    start=time.monotonic()
    folders=BASE/unit
    folders.mkdir(exist_ok=True,parents=True)
    dst=folders/(KEYS[index]+'.json')
    anchors0,q,axis,fold=anchors()
    if dst.is_file():
        val=signed(dst,sha(dst))
        assert val['algorithm']==sha(__file__)and val['packet']==sha(dst.with_suffix('.npz'))
        return
    (x,v),doc=field(index,q,axis,fold)
    all_ranks={}
    log('LOADED',KEYS[index],round(time.monotonic()-start,3))
    for key,u in policies(x,v):
        ranks=top(u,axis)
        all_ranks[key]=ranks
        if key in ('active','smoothed','selective','reversal','assured','low_weak'):
            for tag in ('ind','joint'):
                for name,arr in swaps(u,anchors0[tag+'__latest'],axis,tag+'__'+key):all_ranks[name]=arr
    for name,x in all_ranks.items():
        assert x.shape==(N,10)and np.isin(x,axis).all()and(np.diff(np.sort(x,axis=1),axis=1)>0).all()
    digest=save(dst.with_suffix('.npz'),**all_ranks,**anchors0,q=q,axis=axis,fold=fold)
    pin=note(dst,dict(arms=list(all_ranks),index=index,packet=digest,source=doc,labels=False,
        inputs=[BALANCED,FRONTIER],algorithm=sha(__file__),plan=sha(SCHEDULE),seconds=time.monotonic()-start))
    log('SEALED',KEYS[index],pin,len(all_ranks),round(time.monotonic()-start,3))
if __name__=='__main__':
    values=[int(i)for i in sys.argv[2].split(',')]
    with ThreadPoolExecutor(max_workers=min(len(values),5,THREADS))as pool:
        list(pool.map(lambda i:work(i,sys.argv[1]),values))
