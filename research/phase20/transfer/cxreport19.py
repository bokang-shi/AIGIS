"""Paired supported-role development report for a completely sealed forecast release."""
import csv,sys,json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import cxcontract19 as io
import cxfeatures19 as ft

def evidence(c,stamp):
    # Verify every issued order and declared comparison before touching assay outcomes.
    card=io.pin(c.output/'issued.json',stamp)
    assert not card['later_measurements'] and card['main']=='full__protected'
    assert len(card['files'])==len(ft.SCHEDULE)
    with np.load(io.verified(c.output/'issued.npz',card['forecast']),allow_pickle=False)as f:
        entries={k:f[k]for k in f.files}
    for k,x in entries.items():assert io.sig(x)==card['orders'][k]
    row=entries.pop('row')
    a,b,meta=ft.load(c,card['source'],'row origin ids known group fold veto')
    z=io.years(c)
    loc=np.where(~z.arm&z.test)[0]
    io.equal(loc,row,'future')
    io.equal(row,a.row[20881:],'support slate')
    origin=z.origin[row]
    io.equal(origin,a.origin[20881:],'assignment')
    assert len(loc)==21470 and np.unique(origin).size==len(loc)
    n=len(loc);ids=a.ids[20881:];original=entries['original']
    veto=a.veto[20881:]
    assert veto.sum()==75 and len(a.row)==42351
    for name,x in entries.items():
        assert x.shape==(n,10) and (np.diff(np.sort(x.astype('i4'),axis=1),axis=1)>0).all()
        assert x.min()>=0 and x.max()<20429
        assert (x[:,:,None]==ids[:,None,:]).any(2).all()
        assert np.array_equal(b.known[original],b.known[x])
        assert np.array_equal(original[~b.known[original]],x[~b.known[original]])
        if name!='original':io.equal(x[veto],entries['sequence'][veto],'veto')
    assert 'full__protected'in entries
    # This development role has its own identity, report, publication and time checks.
    pane=io.source(c,'panel')
    e=io.npfile(pane,'q t first last year q_year_max report_doc report_pair report_ep report_year')
    g=io.get(c,'guard','conservative_supported_late_query_keep conservative_supported_late_pair_keep conservative_supported_late_report_keep')
    cells=np.flatnonzero(g.conservative_supported_late_pair_keep&np.isin(e.q,origin))
    assert g.conservative_supported_late_query_keep[origin].all()
    keep=np.isin(e.report_pair,cells)
    for check in (e.year[origin],e.q_year_max[origin],e.first[cells],e.last[cells],e.report_year[keep]):
        assert (check==2025).all()
    keep&=g.conservative_supported_late_report_keep
    seen=e.report_pair[keep]
    io.equal(np.unique(seen),cells,'reported pairs')
    at=np.full(len(e.year),-1,'i4');at[origin]=np.arange(n)
    q=at[e.q[cells]];t=e.t[cells].astype('i4')
    assert q.min()>=0 and np.array_equal(np.unique(q),np.arange(n)) and a.known[t].all()
    assert len(np.unique(q*20429+t))==len(q)
    with np.load(pane,allow_pickle=False)as f:y=f['y'][cells]==1
    count=np.bincount(q[y],minlength=n)
    assert y.sum()==19266 and (~y).sum()==4927 and (count>0).sum()==17884
    addr=np.searchsorted(cells,seen)
    ep=np.unique(e.report_ep[keep],return_inverse=True)[1].ravel()
    doc=e.report_doc[keep].astype('i4')
    events=np.unique(np.column_stack((q[addr],doc,ep,addr)),axis=0)
    split=1+np.flatnonzero(np.any(np.diff(events[:,:3],axis=0),axis=1))
    pairs=[];units=0;papers=[]
    for block in np.split(events,split):
        u=block[:,3]
        if len(block)<2 or y[u].all()or not y[u].any():continue
        units+=1;papers.append(block[0,1])
        pairs.extend((int(p),int(w))for p in u[y[u]]for w in u[~y[u]])
    contrasts=np.array(pairs)
    assert len(contrasts)==1193 and units==977 and len(np.unique(papers))==33
    prior=b.past[np.searchsorted(b.targets,t)]
    previous=np.isin(t,e.t[z.supported_late_address])
    return NS(q=q,t=t,y=y,ids=ids,n=n,count=count,positive=count>0,group=z.component[row],
       contrasts=contrasts,units=units,studies=len(np.unique(papers)),veto=veto,history=prior,
       recent=previous,address=io.sig(cells),baseline=original,orders=entries,source=card['source'])

def score(d,order):
    q=d.q;y=d.y
    ranks=np.full(len(y),11,'i2')
    pair,pos=np.nonzero(order[q]==d.t[:,None])
    ranks[pair]=pos+1
    hit=ranks<=10
    x=np.zeros(order.shape,'i2')
    x[q[hit&y],ranks[hit&y]-1]=1
    ap=(x.cumsum(1)*x/np.arange(1,11)).sum(1)/np.maximum(1,d.count)
    assert np.array_equal(x.sum(1),np.bincount(q[hit&y],minlength=d.n))
    a,w=ranks[d.contrasts.T]
    pref=np.where(a<w,1.,np.where(a>w,0.,.5))
    both=(a<=10)&(w<=10)
    pos=d.positive
    result={'map':ap[pos].mean(),'hit1':x[pos,0].mean(),'hit10':x[pos].any(1).mean(),
           'recall':(x[pos].sum(1)/d.count[pos]).mean(),'preference':pref.mean(),
           'both':both.sum(),'both_preference':pref[both].mean()if both.any()else None,
           'seen_t':np.unique(d.t[y&hit]).size}
    for k in [1,3,5,10]:
        result['a'+str(k)]=((ranks<=k)&y).sum()
        result['w'+str(k)]=((ranks<=k)&~y).sum()
    return NS(order=order,ap=ap,ranks=ranks,hit=hit,preference=pref,summary=result)

def interval(group,diff):
    keys,j,w=np.unique(group,return_counts=True,return_inverse=True)
    sums=np.bincount(j.ravel(),weights=diff)
    assert np.isclose(sums.sum(),diff.sum())
    rng=np.random.default_rng(167191)
    use=rng.integers(0,len(keys),size=(4096,len(keys)))
    distribution=sums[use].sum(1)/w[use].sum(1)
    lo,hi=np.quantile(distribution,[.025,.975])
    return dict(delta=diff.mean(),lo=lo,hi=hi,omission_min=((sums.sum()-sums)/(len(diff)-w)).min(),
          equal_weight=(sums/w).mean(),groups=len(w),up_groups=(sums>1.e-11).sum(),down_groups=(sums< -1.e-11).sum())

def contrast(d,old,new):
    loc=d.positive
    delta=new.ap[loc]-old.ap[loc]
    same=d.group[d.q[d.contrasts[:,0]]]
    change=interval(d.group[loc],delta)
    pref=interval(same,new.preference-old.preference)
    oldset=np.sort(old.order,1);newset=np.sort(new.order,1)
    gain=new.hit&~old.hit;loss=old.hit&~new.hit
    votes=np.bincount(d.t[d.y],weights=(new.hit[d.y].astype('i2')-old.hit[d.y]),minlength=20429)
    change.update(dict(preference_delta=pref['delta'],pref_low=pref['lo'],pref_high=pref['hi'],
       improved=int((delta>1.e-11).sum()),worse=int((delta< -1.e-11).sum()),
       changed_rows=np.any(old.order!=new.order,axis=1).sum(),changed_membership=np.any(oldset!=newset,axis=1).sum(),
       a_gain=(gain&d.y).sum(),a_loss=(loss&d.y).sum(),w_gain=(gain&~d.y).sum(),w_loss=(loss&~d.y).sum(),
       gain_targets=(votes>0).sum(),loss_targets=(votes<0).sum(),
       biggest_gain=int(votes.max()),remaining_gain=int(votes.sum()-votes.max())))
    return change

def subgroups(d,baseline,test):
    groups={'all':np.ones(len(d.y),'?'),'rare_100':d.history<=100,
            'middle_101_500':(d.history>100)&(d.history<=500),'common_501':d.history>500,
            'no_2024_support':~d.recent,'has_2024_support':d.recent,
            'one_active':d.count[d.q]==1,'multiple_active':d.count[d.q]>1}
    out={}
    for key,sel in groups.items():
        act=sel&d.y;wk=sel&~d.y
        out[key]=dict(active=act.sum(),weak=wk.sum(),targets=np.unique(d.t[act]).size,
             previous_active=(baseline.hit&act).sum(),previous_weak=(baseline.hit&wk).sum(),
             new_active=(test.hit&act).sum(),new_weak=(test.hit&wk).sum(),
             active_first=((test.ranks==1)&act).sum(),weak_first=((test.ranks==1)&wk).sum(),
             proteins_seen=np.unique(d.t[act&test.hit]).size)
    return out

def ceilings(d):
    out={}
    for k in (10,18,24,28,32):
        hit=(d.t[:,None]==d.ids[d.q,:k]).any(1)
        x=np.bincount(d.q[d.y&hit],minlength=d.n)
        out[str(k)]=dict(active=(hit&d.y).sum(),weak=(hit&~d.y).sum(),
             queries=int(np.sum(x>0)),targets=np.unique(d.t[hit&d.y]).size,
             oracle_map=(np.minimum(x[d.positive],10)/d.count[d.positive]).mean())
    return out

def evaluate(c,issue):
    d=evidence(c,issue)
    s={name:score(d,w)for name,w in d.orders.items()}
    start=s['original'];baseline=s['sequence'];main=s['full__protected']
    assert abs(start.summary['map']-.6798838213992822)<1.e-10
    assert baseline.summary['a10']==14661 and baseline.summary['w10']==2526
    assert abs(baseline.summary['map']-.6821585890376429)<1.e-5
    ci={k:contrast(d,baseline,v)for k,v in s.items()}
    estimates={k:v.summary for k,v in s.items()}
    summary={k:dict(**v.summary,**ci[k])for k,v in s.items()}
    focal=['original','sequence']+[k+'__protected'for k in ft.RUNS]+[k for k in s if k.startswith('full__')and k!='full__protected']
    vs={k:contrast(d,s[k],main)for k in focal}
    sub={k:subgroups(d,baseline,s[k])for k in focal}
    upper=ceilings(d)
    def report(path):
        with path.open('w',encoding='utf8',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=['name',*summary['sequence']],delimiter='\t',lineterminator='\n')
            writer.writeheader()
            for name,rec in summary.items():writer.writerow(dict(name=name,**rec))
    digest=io.write(c.output/'prediction.tsv',report)
    public=dict(sample={'earlier':20881,'later':d.n,'positive_queries':d.positive.sum(),'active':d.y.sum(),
          'weak':(~d.y).sum(),'measured_comparisons':len(d.contrasts),'matched_cells':d.units,'studies':d.studies},
       source=d.source,issue=issue,assessment=io.sha(Path(__file__)),table=digest,opportunity=upper,
       primary=summary['full__protected'],earlier=estimates['original'],corrected=estimates['sequence'],
       comparison=vs,subgroups=sub,address=d.address)
    proof=io.note(c.output/'assessment.json',public)
    io.say('CEILING',str(upper))
    columns='map delta lo hi a1 a10 w1 w10 preference a_gain a_loss w_gain w_loss remaining_gain'.split()
    io.say('READOUT','name',' '.join(columns))
    for k in focal:io.say('METRIC',k,*[round(float(summary[k][s]),7)for s in columns])
    io.say('SUMMARY',proof,digest)

if __name__=='__main__':evaluate(io.environment(),sys.argv[1])

