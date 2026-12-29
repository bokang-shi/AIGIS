"""Replay the complete original development roster without anchor adjustment.

Run in the active research checkout with AIGIS_PRIVATE set to the retained
runtime directory. Only read the approved development bank. Keep forecasts
and direct output outside the checkout. No inference/training required.
"""
from pathlib import Path
import hashlib,sys,os,json,csv
import numpy as np
HERE=Path(__file__).resolve().parent
VAULT=HERE.parent/'ranking/study_v7/source'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(VAULT/'vault.py')=='3ef6169052f5ec1dd40493df09f4439dfd38ac1d3579f491358791a662467e4b'
assert sha(VAULT/'readout.py')=='4f4877626df30b21ce757f72d4ac23a0fb85d10c1588cfae23793942b4527ce6'
sys.path.insert(0,str(VAULT))
import vault as h
from readout import Audit,paired
SCHEMA={'lists':'d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de',
        'orders_v12':'0f464aec13052f278c4b82b67582b22bf89ef44e7a2a2b27c5fb332a5292b90c',
        'orders_v14':'142cbd0667063f3e6e0846d6f4e3d62b15a8805cfd478a29db7cfd0af9d75641',
        'orders_v15':'d8f3bac0c55289dac573ea23ba24c2a8d6174c02d4c88cc7a7ce5aa1ed77a391'}
SEALED='0d010366f4069cf159bb578354761d70147de697c2490d4448fe18fbafd4db52'
GRADE='510542602e80a0841536324273751e089891969a587f78dd434312bcf33ec01e'
PICKS={'ind_target':'fused__prefix_0_all','joint_target':'fused__quiet_3_all',
       'ind_balanced':'fused__prefix_0_all','joint_balanced':'mix__order_3_40_all'}
BASE=h.ROOT/'phase22_2026-12-29'
POOL=BASE/'ranking/retrospective/menus'
SOURCE=BASE/'results/attribution/bComposeC'
def arrays():
    deck=h.roster();addr=np.flatnonzero(deck['safe'])
    orders=h.starts()
    sealed=h.file(h.check(SOURCE/'issued.json',SEALED))
    assert not sealed['labels'] and sealed['script']==sha(HERE/'transplant22.py')
    retained={}
    for key,pin in SCHEMA.items():
        a=h.read(h.check(POOL/(key+'.npz'),pin))
        h.eq(a['axis'],deck['eligible']);h.eq(a['q'],addr);h.eq(a['fold'],deck['fold'][addr])
        for i,mode in enumerate(('ind','joint')):
            for field in ['target','balanced']:
                if field not in a:continue
                x=orders[mode].copy()
                rows=a[field][:,i]
                x[addr]=rows
                h.checkorder(x,a['axis'])
                retained[mode+'_'+key+'_'+field]=x
                if key!='orders_v15':continue
                entry=mode+'_'+field;name=PICKS[entry]
                p=SOURCE/(entry+'.npz')
                u=h.read(h.check(p,sealed['predictions'][entry]),'q',name)
                h.eq(u['q'],addr);idx=u[name]
                h.eq(np.sort(idx,1),np.broadcast_to(np.arange(10),idx.shape))
                new=x.copy();new[addr]=rows[np.arange(len(addr))[:,None],idx]
                h.eq(np.sort(new,1),np.sort(x,1));h.eq(new[~np.isin(np.arange(len(x)),addr)],x[~np.isin(np.arange(len(x)),addr)])
                h.checkorder(new,a['axis'])
                retained[mode+'_final_'+field]=new
    for m in ['ind','joint']:retained[m+'_xx']=orders[m]
    return retained

def table(dest,name,rows):
    p=dest/(name+'.tsv')
    with p.open('w',newline='',encoding='utf-8')as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:'NA' if x is None or (isinstance(x,float) and not np.isfinite(x))else x for k,x in row.items()})
    return {'rows':len(rows),'sha256':sha(p)}
def labels(a,x):
    address=np.arange(len(x),dtype='i8')[:,None]*h.P+x
    v=np.zeros_like(address,np.int8)
    for sign,idx in zip([1,-1],a.acc):
        use=np.isin(address,idx,kind='sort')
        assert not v[use].any();v[use]=sign
    return v
def curve(a,x):
    y=labels(a,x)
    pos=(y==1);weak=(y==-1)
    p=np.cumsum(pos,1);w=np.cumsum(weak,1)
    t=np.arange(1,11)[None]
    ap=np.cumsum(pos*p/t,1)/np.maximum(1,a.yes[:,None])
    pref=(np.cumsum(pos*(a.no[:,None]-w),1)+.5*(a.yes[:,None]-p)*(a.no[:,None]-w))/np.maximum(1,a.yes[:,None]*a.no[:,None])
    return dict(ap=ap,preference=pref,recall=p/np.maximum(1,a.yes[:,None]),
                hit=(p>0).astype('f'),active=p,weak=w)
def bands(a):
    m=a.bank==0
    masks={'all':np.ones(len(a.pos),bool),'later':m,'earlier':~m,'one':a.yes==1,
           'two_to_four':(a.yes>=2)&(a.yes<=4),'five_plus':a.yes>=5,'mixed':a.mix,
           'measured_weak_only':(a.no>0)&~a.pos,'low_similarity':m&(a.sim<.5),
           'moderate_similarity':m&(a.sim>=.5)&(a.sim<.7),'high_similarity':m&(a.sim>=.7)}
    for k in range(4):masks['later_role_'+str(k)]=m&(a.fold==k)
    return masks
def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'receipt.json').exists()
    z=arrays()
    h.npz(dest/'reconstructed.npz',**z)
    fingerprints={k:h.sig(x)for k,x in z.items()}
    h.report(dest/'locked.json',dict(files=SCHEMA,selected=PICKS,orders=fingerprints,labels=False,receipt=SEALED))
    audit=Audit()
    receipt=h.file(h.check(SOURCE/'verified.json',GRADE))
    assert receipt['issued']==SEALED
    raw=h.check(SOURCE/'scores.tsv',receipt['tables']['scores'])
    with raw.open(encoding='utf8')as stream:reference=list(csv.DictReader(stream,delimiter='\t'))
    old=h.read(h.check(h.EARLY/'bank_dev.npz',h.BANK),'rank_original','rank_full_0_0__balanced_display')
    for (mode,x),metric in zip(zip(['ind','joint'],old.values()),[.7519254371,.79151818759]):
        h.checkorder(x,np.flatnonzero(audit.ok))
        mk=audit.summary(audit.flags(x))['map10']
        print('PRIOR',mode,mk,flush=True)
        if abs(mk-metric)<1.e-7:z[mode+'_previous']=x
    summaries=[];thresh=[];effects=[];turns=[];choices=[]
    for k,x in z.items():
        vals=audit.flags(x);d=audit.summary(vals)
        print('REPLAY',k,d['map10'],d['a10'],d['w10'],flush=True)
        if '_final_' in k:
            mode,_,field=k.split('_')
            view,policy=PICKS[mode+'_'+field].split('__')
            r,=[r for r in reference if tuple(r[t] for t in ['mode','slate','view','policy'])==(mode,field,view,policy)]
            for key,name in [('ap','map10'),('a1','a1'),('w1','w1'),('a10','a10'),('w10','w10'),('recall','recall10'),('pref','choice')]:
                assert abs(d[name]-float(r[key]))<1.e-8,(k,key,r[key],d[name])
        summaries.append(dict(policy=k,**d,digest=h.sig(x)))
        c=curve(audit,x)
        assert np.allclose(vals['map10'],c['ap'][:,-1]) and np.allclose(vals['choice'],c['preference'][:,-1])
        for j in range(10):
            thresh.append(dict(policy=k,k=j+1,map=c['ap'][audit.pos,j].mean(),
                hit=c['hit'][audit.pos,j].mean(),recall=c['recall'][audit.pos,j].mean(),
                preference=c['preference'][audit.mix,j].mean(),active=c['active'][:,j].sum(),weak=c['weak'][:,j].sum()))
    tests=[]
    for mode in ['ind','joint']:
        for field in ['target','balanced']:
            zkey=mode+'_final_'+field
            for baseline in ['previous','xx','lists_target','orders_v12_target','orders_v15_'+field]:
                if mode+'_'+baseline in z:tests.append((zkey,mode+'_'+baseline))
            if mode=='joint':tests.append((zkey,'ind_final_'+field))
        tests.append((mode+'_final_target',mode+'_final_balanced'))
    masks=bands(audit)
    for new,old in tests:
        right,left=z[new],z[old]
        A=curve(audit,right);B=curve(audit,left)
        change=(right!=left)
        overlap=(right[:,:,None]==left[:,None,:])
        inside=overlap.any(2)
        outgoing=~overlap.any(1)
        assert np.all((~inside).sum(1)==outgoing.sum(1))
        va=labels(audit,right);vb=labels(audit,left)
        added=np.where(~inside,va,0)
        omitted=np.where(outgoing,vb,0)
        turns.append(dict(policy=new,base=old,lists=change.any(1).sum(),leaders=change[:,0].sum(),
            memberships=(~inside).any(1).sum(),added=(~inside).sum(),gain=(added>0).sum(),
            lost=(omitted>0).sum(),new_weak=(added<0).sum(),old_weak=(omitted<0).sum(),
            unchanged=(~change.any(1)).sum(),order_only=(change.any(1)&inside.all(1)).sum(),
            changed_earlier=change[h.N:].any(1).sum(),changed_alias=change[15874].any()))
        # Count exact measured active–weak pairs as a complement to the equal-query preference metric.
        for tag,idx in masks.items():
            for k in (1,3,10):
                for metric in A:
                    subset=idx.copy()
                    if metric in ('hit','ap','recall'):subset &= audit.pos
                    elif metric=='preference':subset &= audit.mix
                    if not subset.any():continue
                    x=A[metric][subset,k-1].astype('d')
                    y=B[metric][subset,k-1].astype('d')
                    mark=paired(x-y,audit.groups[subset])
                    scale=len(x)if metric in ('weak','active')else 1.
                    effects.append(dict(policy=new,baseline=old,scope=tag,k=k,metric=metric,n=len(x),
                        groups=mark['groups'],before=y.mean()*scale,after=x.mean()*scale,delta=mark['delta']*scale,
                        lo=mark.get('lo',np.nan)*scale,hi=mark.get('hi',np.nan)*scale,
                        up=int((x>y+1.e-10).sum()),down=int((y>x+1.e-10).sum()),
                        omit_best=mark.get('minusbest',np.nan)*scale,omit_three=mark.get('minusthree',np.nan)*scale))
        for k in [1,3,10]:
            both=audit.mix
            weights=audit.yes[both]*audit.no[both]
            pref0=B['preference'][both,k-1];pref1=A['preference'][both,k-1]
            choices.append(dict(policy=new,base=old,k=k,n=both.sum(),pairs=weights.sum(),
                before=np.average(pref0,weights=weights),after=np.average(pref1,weights=weights),
                delta=np.average(pref1-pref0,weights=weights)))
    rec={name:table(dest,name,rows)for name,rows in [('scores',summaries),('curves',thresh),
        ('changes',turns),('effects',effects),('pairs',choices)]}
    h.report(dest/'receipt.json',dict(program=sha(__file__),source=GRADE,issue=SEALED,
        packet=sha(dest/'reconstructed.npz'),lock=sha(dest/'locked.json'),original_bank=h.BANK,
        sources=SCHEMA,policies=PICKS,raw=rec,production=False,reserved_evaluations=False))
    print('VERIFIED',sha(dest/'receipt.json'))
if __name__=='__main__':run(h.OUT/'replay'/sys.argv[1])
