"""Sealed annual duel and preference comparison on the 18,323 eligible development queries."""
from prospect_duel22 import folder,digest,sha,Path,data,NS,json,log,os,mix,np,atomic
from contest_metrics_late22 import initiative,summarize
import gzip
LATER='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
PINS=dict(rkDuelA='759961e52c13586581e823c71f0a63a90bb634a01ad2de45a453345185e81b56',
    rkDuelB='7a211dc2f01f34026b00fae65512a1b4ca08a718834c93cc6d0cba64efbaea2b',
    rkDuelC='e778a27b94c0735e78563034b666c05edf42fe28132ae659344280af72f35aff',
    rkDuelD='29aee6771ece9efd79275a245b82df27dc62ae38cf809400b699bef7bf2641be',
    rkDuelE='4aaf7b897a2ddbd55ee7d4f4d94e20f8e235506a2d046a53c9d74678d2e32423',
    rkDuelF='65fb3ea06d6d1540d231e92a167fb54e5b124535e224a7a26ffb428c1f42df06',
    rkOpposeA='43181df0b7665c5e374b0bd203c937b4c55f9155c8ef75ec267c5698d6543ed6',
    rkOpposeB='ef6b628b8a27f48d905432964637b07de6b520797e814d2af0bf3574135d3be3',
    rkOpposeC='3d1e4c4d13be1924c937ae90a5d6c52efc3aea25ba173598754ffdd6b942ebee',
    rkOpposeD='d54a9161d1b0f2a3ff309fba42631b57f6695b9ca15196027163b285fa553212',
    rkOpposeE='18f47a9ccfbd69945674063f6a03c97562a450f485f9e4ec987e44ee1f17a9bb',
    rkOpposeF='83b760e712745f24f306cc6f2dff07390ae263563703cb67d93d31fc48e2561b')
EQ=np.testing.assert_array_equal
def verify():
    contents={}
    for name,pin in PINS.items():
        root,_=folder(name)
        primary=name.startswith('rkDuel')
        p=root/('forecast.json'if primary else'estimates.json')
        assert sha(p)==pin
        card=json.loads(p.read_bytes())
        if primary:
            a=data(root/'final.npz',card['archive'],card['maps'])
            for k,h in card['maps'].items():assert digest(a[k])==h
            labels=card['keys']
            a['logits']=dict(zip(labels,np.moveaxis(a['scores'],2,0)))
            for k,v in a['logits'].items():assert digest(v)==card['outputs']['2024'][k]
            a['panel']=mix(a['logits'],a['ids'])
            for k,column in zip(card['rules'],np.moveaxis(a['order'],1,0)):
                result=np.take_along_axis(a['ids'],np.argsort(-a['panel'][k],axis=1,kind='stable')[:,:10],1)
                EQ(result,column)
        else:
            assert card['heads']==['signed','observed','active']
            meta=card['forecasts']['2024']
            a=data(root/'issue_2024.npz',meta['file'],meta['fields'])
            for k,h in meta['fields'].items():assert digest(a[k])==h
        assert len(a['q'])==18323 and len(a['axis'])==2117
        contents[name]=NS(**a)
    return contents
def compose(forecasts,a,b,q,axis,labels):
    self=forecasts['rkDuel'+a]
    contest=forecasts['rkOppose'+b]
    for x in (self,contest):
        EQ(x.ids,self.ids);EQ(x.q,q);EQ(x.axis,axis)
    idx=q[:,None].astype('i8')*2637+self.ids
    valid=self.ids>=0
    tri=np.zeros_like(self.ids,'i1')
    for i,y in enumerate(labels):tri[valid&np.isin(idx,y)]=1-2*i
    record=initiative(self.ids,tri,self.panel,contest.duels)
    record.score['conditional']=np.where(valid,self.logits['conditional'],-np.inf)
    record.score['reported']=np.where(valid,self.logits['observed'],-np.inf)
    return record
def native(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def main():
    bank=verify()
    z=data(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['q','pos','neg','groups','fold','ok','sim','article'])
    EQ(z['q'],np.arange(18324));axis=np.flatnonzero(z['ok'])
    q=z['q'][z['q']!=15874]
    labels=[z['pos'],z['neg']]
    pos,weak=[np.bincount(y//2637,minlength=18324)[q]for y in labels]
    assert (pos>0).sum()==14631
    groups=dict(chemistry=z['groups'][q],library=z['fold'][q])
    sim=z['sim'][q]
    splits=dict(all=np.ones(len(pos),bool),distant=sim<.4,low=sim<.5,close=sim>=.6,mixed=(pos>0)&(weak>0),many=pos>1)
    checked={};methods={'ordinary':('AB','AB'),'exclude_series':('AB','CD'),'held':('CD','EF'),'documents':('EF','AB')}
    for trial,(s,t)in methods.items():
        a,b=[compose(bank,j,k,q,axis,labels)for j,k in zip(s,t)]
        out=summarize(a,b,pos,weak,groups,splits,trial)
        checked[trial]=out
        for name in ('duel','hybrid'):
            row=out['changes']['issue/'+name+'/map10']['all']['chemistry']
            log(trial,name,*[round(row[k],7)for k in ('first','second','delta')])
        if trial=='ordinary':
            assert abs(out['changes']['issue/duel/map10']['all']['chemistry']['delta']-.0238986435)<1.e-8
    source={k:sha(Path(__file__).with_name(k))for k in ('contest_late22.py','contest_metrics_late22.py',
              'prospect_duel22.py','prospect_oppose22.py')}
    receipt=dict(inputs=PINS,bank=LATER,source=source,approaches=methods,eligibility=digest(q),axis=digest(axis),
                 job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    path=folder(os.environ['UNIT'])[0]/'competition.json.gz';path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(dict(report=checked,proof=receipt),default=native,sort_keys=True,allow_nan=False).encode()
    atomic(path,lambda f:f.write(gzip.compress(raw,mtime=0)))
    log('ready',sha(path),path.stat().st_size)
if __name__=='__main__':main()
