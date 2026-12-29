"""Rank and measured preference comparison on the same archived queries.

Targets outside a top-ten list tie at the end. The separate prefix
comparisons require at least one or both members actually to be present.
Only the complete later split can be compared with the new blind contrast.
"""
from preference_rank22 import *
from preference_read22 import input_check
from readout import Audit,paired
from series_read22 import evaluate
from isomer_compare22 import links
def scores(p,l,ids):
    menu=ids[p.q]
    keys=[]
    for label in (l.keys[p.left]%P,l.keys[p.right]%P):
        match=menu==label[:,None]
        value=np.where(match.any(1),match.argmax(1)+1,K+1)
        keys.append(value)
    return keys
def within(h,p,v,y,mask):
    if not mask.any():return {}
    query,index,n=np.unique(p.q[mask],return_inverse=True,return_counts=True)
    sample=np.bincount(index,weights=v[mask])/n
    anchor=np.bincount(index,weights=y[mask])/n
    group=h.groups[query]
    return dict(rows=len(query),groups=len(np.unique(group)),comparisons=int(mask.sum()),baseline=sample.mean(),
        preference=anchor.mean(),wins=int((anchor>sample).sum()),losses=int((anchor<sample).sum()),
        contrast=paired(anchor-sample,group))
def compare(h,p,a,orders,details):
    left,right=scores(p,a.d,orders)
    target=p.q*(P*P)+p.pair
    ic=np.searchsorted(a.keys,target);eq(a.keys[ic],target)
    y=.5+.5*np.sign(a.pair['repeated'][ic]*p.direction)
    x=.5+.5*np.sign(right-left)
    mask=left>=0
    report0={'all':within(h,p,x,y,mask)}
    if details:
        for k in (1,3,5,10):
            offered=np.minimum(left,right)<=k;both=np.maximum(left,right)<=k
            code=.5+.5*np.sign(right.clip(max=k+1)-left.clip(max=k+1))
            report0[str(k)]=dict(all=within(h,p,code,y,mask),either=within(h,p,code,y,offered),
                  both=within(h,p,code,y,both),missed=within(h,p,code,y,~offered))
        for tag,idx in [('far',h.sim[p.q]<.4),('near',h.sim[p.q]>=.6),('other',~np.isin(h.groups[p.q],[7,10,20,21]))]:
            report0[tag]=within(h,p,x,y,idx)
    return report0
def evaluate_issued(key,tag):
    path=D/key/'seal.json';m=file(path)
    check(HERE/'preference_rank22.py',m['script']);check(HERE/'preference_gate22.py',m['preferences'])
    for f,k in [('extended_pairs22.py','evidence'),('extended_offer22.py','original')]:check(HERE/f,m[k])
    a=input_check(tag);h=Audit();p=links(h,a.d)
    q=a.d.q
    assert len(np.unique(p.q))==6119
    baselines={k:v[:N]for k,v in h.starts.items()}
    current=packets(q)
    baselines.update({'present_'+k:v for k,v in current.items()})
    extra=release(key);assert extra.receipt==m['model']
    for name,v in extra.offers.items():
        trial=baselines['ind'].copy();trial[q]=v[:,:K]
        baselines['historical_'+name]=trial
    del extra
    desk={}
    for name,v in baselines.items():
        summary=compare(h,p,a,v,True)
        b=h.summary(h.flags(v[q],q),q)
        assert abs(summary['all']['baseline']-b['choice'])<1.e-9
        desk[name]=dict(summary=summary,top_ten=b)
        print(name,round(b['map10'],6),round(b['choice'],6),summary['10']['both'].get('rows'),round(summary['10']['both']['baseline'],5))
    out={}
    for label,prior in current.items():
        info=m['slates'][label]
        assert sig(prior)==info['initial']
        old=h.flags(np.vstack([prior,h.starts[label][N:]]))
        v=read(check(path.parent/(label+'.npz'),info['forecasts']))
        eq(v.pop('q'),q);rows={}
        for mode,diff in v.items():
            trial=prior.copy();trial[q]^=diff
            assert sig(trial[q])==info['rules'][mode]
            eq(np.sort(trial,1),np.sort(prior,1))
            result=evaluate(h,prior,label,old,trial)
            result.update(within=compare(h,p,a,trial,False)['all'])
            rows[mode]=result
        for field in ['order','selective']:
            best=sorted(rows,key=lambda v:-rows[v]['total']['map10']if field=='order'else -rows[v]['within']['baseline'])[:4]
            for key0 in best:
                item=rows[key0]
                print(label,key0,item['moved'],round(item['total']['map10'],7),item['count']['a1'],item['count']['w1'],round(item['within']['baseline'],6))
        out[label]=rows
    report(path.parent/(tag+'_readout.json'),dict(input=sha(path),preferences=a.receipt,method=sha(Path(__file__)),source=BANK,
        evaluation=sha(HERE/'series_read22.py'),baseline=desk,changes=out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('method');p.add_argument('preference')
    v=p.parse_args();evaluate_issued(v.method,v.preference)
