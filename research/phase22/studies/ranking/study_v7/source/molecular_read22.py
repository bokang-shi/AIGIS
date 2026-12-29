"""Assess sealed direct graph or ligand–receptor issue packets.

Direct retrieval uses unrestricted top lists. Conditional selectivity uses
only the frozen 50 positions from historical role forecasts; duplicates
are counted once. Incoming slates supply neither training nor inference.
"""
from geometry_metrics22 import *
import argparse
MAIN=OUT/'calibrations'
def contact(name,epoch):
    p=ARCHIVE/('contact_'+name)
    card=file(p/'complete.json')
    details=card['signature'];source=details['packet']
    assert details['cfg']['name']==name and source['identities']==440770 and source['measurements']==690658
    assert source['aliases']=='88140a2e7e0c5200e79844989a67206d0bbda5e752d9b5e248cb6131a270c430'
    assert details['selectors']==INDEP
    for key,digest in details['programs'].items():check(HERE/key,digest)
    key=f'e{epoch}.npz'
    data=read(check(p/key,card['files'][key]))
    q=data['q'];proposal=data['ids']
    eq(q,np.flatnonzero(roster()['safe']))
    assert proposal.shape==(len(q),102)
    return NS(q=q,orders=dict(ut=proposal[:,50:78],positive=proposal[:,78:90],rough=proposal[:,90:]),
           window=proposal[:,:50],controls=data['scores'][:,:50].astype('f'),stamp=sha(p/'complete.json'),
           weights=card['files'][f'e{epoch}.pt'],evaluation=card['files'][key])
def graph(name,epoch):
    p=OUT/'fragments'/name
    record=p/f'e{epoch}.json'
    card=file(record)
    for key,digest in card['protocol']['scripts'].items():check(HERE/key,digest)
    assert card['protocol']['method']['name']==name and card['epoch']==epoch
    key=f'e{epoch}.npz';check(p/f'e{epoch}.pt',card['files'][f'e{epoch}.pt'])
    data=read(check(p/key,card['files'][key]))
    q=data['q'];eq(q,np.flatnonzero(roster()['safe']))
    union=read(check(MAIN/'roster.npz',card['protocol']['probe']))
    eq(union['q'],q);eq(union['eligible'],data['eligible'])
    orders={str(tag):data['ids'][:,j]for j,tag in enumerate(data['heads'])}
    return NS(q=q,orders=orders,window=union['ids'],controls=data['scores'][:,:128].astype('f'),
           stamp=sha(record),weights=card['files'][f'e{epoch}.pt'],evaluation=card['files'][key])
def panel(x):
    z=read(check(ARCHIVE/'orders.npz',INDEP),'q','related__late','incoming',
         'earlier__raw_utility','earlier__raw_rank','earlier__raw_sign')
    eq(z.pop('q'),x.q)
    ids=np.column_stack(list(z.values()))
    idx=np.full((len(ids),P+1),-1,'i2')
    q=np.arange(len(ids))[:,None]
    idx[q,x.window]=np.arange(x.window.shape[1])
    pos=idx[q,ids]
    assert np.all(pos>=0)
    eq(x.window[q,pos],ids)
    current=x.controls[q,pos]
    return ids,current
def history(h,x):
    ids,value=panel(x)
    q=x.q
    seen=ids.astype('i8')+q[:,None]*P
    order=np.argsort(ids,kind='stable',axis=1)
    u=np.arange(len(q))[:,None]
    ordered=take(ids,order)
    accepted=np.ones_like(ordered,bool)
    accepted[:,1:]=np.diff(ordered,axis=1)>0
    valid=take(accepted,np.argsort(order,axis=1))
    a,w=[np.isin(seen,c)&valid for c in h.acc]
    na=a.sum(1);nw=w.sum(1)
    use=(na>0)&(nw>0)
    r,s,l,d=np.moveaxis(value,2,0)
    proposals={'sign':l,'response':d,'direct':s,'exposure':r,'split':l+.50*d}
    comparisons={}
    for name,field in proposals.items():
        diff=field[use,:,None]-field[use,None,:]
        eligible=a[use,:,None]&w[use,None,:]
        right=(diff>0).astype('f')+.5*(diff==0)
        win=(right*eligible).sum((1,2))/eligible.sum((1,2))
        comparisons[name]=paired(win-.50,h.groups[q[use]])
    return dict(pairs=int((na*nw).sum()),queries=int(use.sum()),excess_above_half=comparisons)
def investigate(prefix,name,epoch):
    model=contact if prefix=='contact'else graph
    x=model(name,epoch);h=Audit()
    wide=read(check(OUT/'controls/margin.npz','1461f5d53af446e10e3164aedd9c92d973111b75cf5a6a30963df820e77edbc1'),'ids')['ids'][x.q]
    old=incumbent(h,x.q)
    measures=numbers(h,x.q,x.orders,wide,old);performance=history(h,x)
    for tag,row in measures['arms'].items():
        t=row['overall'];s=row['budgets'][10]
        print(prefix,name,epoch,tag,round(t['map10'],5),t['a1'],t['w1'],t['a10'],t['w10'],s['new_counts']['ind'],s['beyond_nomination'])
    print('conditions',performance['pairs'],performance['queries'],
           {k:round(.5+v['delta'],5)for k,v in performance['excess_above_half'].items()})
    report(MAIN/f'{prefix}_{name}_e{epoch}.json',dict(source=sha(Path(__file__)),script=sha(HERE/'geometry_metrics22.py'),
            stamp=x.stamp,weights=x.weights,results=measures,packet=x.evaluation,conditional=performance))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prefix',choices=['graph','contact'])
    p.add_argument('name')
    p.add_argument('epochs',type=int,nargs='+')
    a=p.parse_args()
    for e in a.epochs:investigate(a.prefix,a.name,e)
