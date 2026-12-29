"""Evaluate sealed retrospective dual-source models on the approved later roles."""
from molecular_attribution22 import *
from extended_pairs22 import EXPAND
from scipy.special import logit,expit
import argparse
BASE=OUT/'retrospective'
def issue(name,epoch=None):
    root=BASE/name
    if not epoch:epoch=max(int(p.stem[1:])for p in root.glob('e*.json'))
    p=root/f'e{epoch}.json';m=file(p)
    signature=m['protocol'];spec=signature['method']
    assert spec['name']==name and epoch==m['epoch']
    for script,h in signature['scripts'].items():check(HERE/script,h)
    check(EXPAND/'union.json',signature['input']['guard'])
    for tag,h in m['files'].items():check(root/tag,h)
    x=read(p.with_suffix('.npz'))
    z=roster();eq(x['q'],np.flatnonzero(z['safe']));eq(x['eligible'],z['eligible'])
    assert sig(x['ids'])==m['menu']
    order={str(tag):x['ids'][:,j]for j,tag in enumerate(x['heads'])}
    for y in order.values():
        assert y.shape==(len(x['q']),32)and np.isin(y,z['eligible']).all()and np.all(np.diff(np.sort(y),axis=1)>0)
    doc=NS(orders=order,spec=spec,q=x['q'],eligible=x['eligible'],epoch=epoch,seal=sha(p),weights=None,
           capture=m['files'][f'e{epoch}.npz'],trace=signature['input'])
    if 'logits'in x:
        assert epoch==spec['epochs']
        v=read(check(OUT/'calibrations/roster.npz',signature['screen']),'q','eligible','ids')
        eq(v['q'],x['q']);eq(v['eligible'],x['eligible'])
        doc.weights=m['files'][f'e{epoch}.pt']
        doc.logits=x['logits']
        doc.window=v['ids']
        assert doc.logits.shape==(len(doc.q),152,8)
    return doc
def branch(y,scope):
    v=y.logits[:,:128].astype('f')
    r,a,s,h,b,w,px,exposure=np.moveaxis(v,2,0)
    if scope=='cp':outputs=r,a,s,px
    elif scope=='wide':outputs=h,b,w,px
    elif scope=='consensus':
        def mixture(x,y):return logit((.52*expit(x)+.48*expit(y)).clip(.000001,.999999))
        outputs=mixture(r,h),mixture(a,b),.52*s+.48*w,px
    else:raise ValueError(scope)
    return NS(q=y.q,window=y.window,controls=np.stack(outputs,2))
def counts(h,q,source):
    key=q[:,None].astype('i8')*P+source
    relevant,weak=(np.isin(key,v)for v in h.acc)
    return dict(active=int(relevant.sum()),weak=int(weak.sum()),any=int(relevant.any(1).sum()))
def grade(name,epoch):
    h=Audit();x=issue(name,epoch)
    ref=graph('no_bitset',19);eq(x.q,ref.q)
    q=x.q;idx=h.pos[q];g=h.groups[q]
    primary=h.flags(ref.orders['combined'][:,:10],q)
    new={};scopes={}
    for label,orders in x.orders.items():
        t=h.flags(orders[:,:10],q)
        result=dict(whole=h.summary(t,q),nominees=counts(h,q,orders))
        for key,rows in [('all',idx),('novel',idx&(h.sim[q]<.4)),('near',idx&(h.sim[q]>=.6)),
                ('outside',idx&~np.isin(g,[2,7,27])),('single',h.yes[q]==1),('multiple',h.yes[q]>1)]:
            diff=t['map10']-primary['map10']
            result[key]=dict(mean=t['map10'][rows].mean(),**paired(diff[rows],g[rows]))
        new[label]=result
        print(label,*[round(float(result[k]['mean']),5)for k in ('all','novel','near','outside')],
             *(result['whole'][k]for k in ('a1','w1','a10','w10')),result['nominees']['active'])
    if hasattr(x,'logits'):
        for k in (['cp']if x.spec['policy']=='core'else ['cp','wide','consensus']):
            values=history(h,branch(x,k))
            assert values['queries']==4719 and values['pairs']==6853
            print('paired',k,*[round(.5+float(values['excess_above_half'][x]['delta']),5)for x in ('sign','direct','split')])
            scopes[k]=values
    output=BASE/'scores'/f'{name}_{x.epoch}.json'
    report(output,dict(name=name,epoch=x.epoch,issue=x.seal,weights=x.weights,reference=ref.stamp,
        labels=BANK,reference_type='no_bitset_19_combined',script=sha(Path(__file__)),counts=x.trace,
        arms=new,assays=scopes))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('epochs',nargs='*',type=int)
    a=p.parse_args()
    for j in a.epochs or [None]:grade(a.name,j)
