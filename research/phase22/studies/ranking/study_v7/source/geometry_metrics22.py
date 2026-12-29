"""Inspect predictive strength and nomination opportunity on signed experimental releases."""
from analogues22 import baseline
from readout import *
from types import SimpleNamespace as NS
ROOTOUT=OUT/'calibrations'
def numbers(h,q,lists,full,original):
    # Candidate recall counts include every measured active association,
    # keeping inaccessible target IDs in the denominator.
    active=h.acc[0]
    where=np.searchsorted(q,active//P)
    use=(where<len(q))&(q[where.clip(max=len(q)-1)]==(active//P))
    target=(active%P)[use]
    rx=where[use];yes=h.yes[q];n=active[use];group=h.groups[q]
    old={k:(v[rx]==target[:,None]).any(1)for k,v in original.items()}
    labels=old['ind']|old['joint']
    roster=(full[rx]==target[:,None]).any(1)
    ranges={'all':np.ones(len(rx),bool),'low_support':np.isin(h.support[target],['1-5','6-25']),
        'novel':h.sim[q[rx]]<.4,'near':h.sim[q[rx]]>=.6,
        'hard':~old['ind'],'off_slate':~roster,'outside':~np.isin(group[rx],[2,7,27]),
        'multi':yes[rx]>1,'kinase':h.family[target]=='Kinase'}
    bounds={};performance={};matrix=[];byorder={}
    for name,order in lists.items():
        assert order.shape[0]==len(q)and order.shape[1]>=10
        assert np.all(np.diff(np.sort(order,axis=1),axis=1)>0)
        ref=order[:,:10]
        prediction=h.flags(ref,q)
        placement=np.where(order[rx]==target[:,None],np.arange(1,order.shape[1]+1),999).min(1)
        byorder[name]=placement
        grade=h.summary(prediction,q)
        rows={}
        for k in (1,3,5,10,20,40):
            if k>order.shape[1]:continue
            seen=placement<=k
            memo={tag:dict(positives=int(m.sum()),found=int((m&seen).sum()))for tag,m in ranges.items()}
            available=dict(new_counts={key:int((seen&~retained).sum())for key,retained in old.items()},
                       beyond_both=int((seen&~labels).sum()),beyond_nomination=int((seen&~roster).sum()))
            rows[k]=dict(**available,counts=memo)
        performance[name]=dict(overall=grade,budgets=rows)
        matrix.append(placement)
    return dict(arms=performance,associations=len(target),nominated=int(roster.sum()),issued=int(labels.sum()),
              all_offered=int(np.any(np.stack(matrix,1)<999,1).sum()),active=sig(n))
def atom(path):
    card=path/'book.json';log=file(card)
    source=log['configuration'];check(HERE/'atom_search22.py',source['source'])
    check(HERE/'atom_tables22.cpp',source['native'])
    forecasts=read(check(path/'orders.npz',log['orders']))
    q=forecasts.pop('q');menu=forecasts.pop('probes')
    first=roster()['safe'];eq(np.sort(q),np.flatnonzero(first))
    orders={key+'__'+protocol:u[:,j]for key,u in forecasts.items()for j,protocol in enumerate(source['heads'])}
    return q,orders,sha(card),menu
def incumbent(h,q):
    starts=baseline('disjoint')
    return {k:v[q]for k,v in starts.items()}
def evaluate(label):
    path=ARCHIVE/label
    if label=='atom1':q,orders,source,menu=atom(path)
    else:raise ValueError(label)
    h=Audit();old=incumbent(h,q);eq(menu[:,:10],h.starts['ind'][q])
    wide=read(check(OUT/'controls/margin.npz','1461f5d53af446e10e3164aedd9c92d973111b75cf5a6a30963df820e77edbc1'),'ids')['ids'][q]
    grade=numbers(h,q,orders,wide,old)
    print(label,grade['associations'],grade['nominated'],grade['issued'],grade['all_offered'])
    for k,d in grade['arms'].items():
        a=d['overall'];x=d['budgets'][10];y=d['budgets'][40]
        print(k,round(a['map10'],4),a['a1'],a['w1'],a['a10'],a['w10'],x['new_counts']['ind'],
             x['beyond_nomination'],y['beyond_nomination'])
    report(ROOTOUT/(label+'_diagnostic.json'),dict(program=sha(Path(__file__)),origin=source,results=grade,
                 baseline=sha(OUT/'certification/companions.json')))
if __name__=='__main__':evaluate('atom1')
