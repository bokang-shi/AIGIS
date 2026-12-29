"""Retrospective competition on the entire reviewed development calendar.

Compare all 128 new nominees, first 32 in the separate unfamiliar queue and
one displacement in the joint budget of ten. "Joint budget" here means a shared
number of slots. Every prediction is for one molecule without other query rows.
"""
import os,json,csv,sys,hashlib,time
from pathlib import Path
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE=Path(os.environ['XIX'])/'results/transfer'
ROOT=Path(os.environ['XXII'])/'results/discovery'
ISSUE='7c09fe1f0dce119c0d8fa059d2585b84fac9e55722dde06327be756250c9a2b9'
SET='ffab66c289308537d82bdf9578f7ca153e206de4630752c77e9b47db095f8ff5'
EVENT='c25fe0ea8ec29af029d0337aa13f4297a4dd4e6a21b14cfb4b182161a28d3500'
ARMS=['aligned','reassigned','early','sequence','structure','null_region']
VIEWS=[(a,False)for a in ARMS]+[('aligned',True),('reassigned',True)]
def sha(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pin(f,digest):
    assert sha(f)==digest,f
    return json.loads(f.read_bytes())
def arr(p,h,variables=None):
    assert sha(p)==h,p
    with np.load(p)as f:return {k:f[k]for k in (variables or f.files)}
def write(path,rows):
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    return sha(path)
def historical():
    p=BASE/'pseudo_calendar_a'
    x=pin(p/'place.json',SET)
    prior=pin(p/'open_prior.json',x['issuer'])
    old=arr(p/'place.npz',x['decisions'],['row','year','known'])
    assert not prior['outcomes'] and not x['assay_signs']
    arms=x['arms']
    years=[]
    for t in range(2021,2024):
        card=pin(p/f'unrated{t}.json',prior['forecasts'][str(t)])
        assert card['year']==t and not card['outcomes'] and card['arms']==arms and card['depth']==32
        pkt=arr(p/f'unrated{t}.npz',card['forecast'],['row','ids','risk','link'])
        keep=old['year']==t
        np.testing.assert_array_equal(pkt['row'],old['row'][keep])
        years.append(pkt)
    return NS(**old,arms=arms,dated=years)

def outcomes(hist):
    a=NS(**arr(BASE/'mixed_entry_a/addresses.npz',EVENT))
    use=(a.year>=2021)&(a.year<=2023)
    keep=use[a.q]
    ix=np.cumsum(use)-1
    b=NS(**{k:getattr(a,k)[use]for k in ['year','chemical','group','count','kind']},
         **{k:getattr(a,k)[keep]for k in ['role','family','t','active','weak','mapped','pdb','dated']},q=ix[a.q[keep]])
    np.testing.assert_array_equal(b.year,hist.year)
    np.testing.assert_array_equal(b.chemical,hist.row)
    assert len(b.q)==71170 and len(b.chemical)==60751 and (b.count>0).sum()==48022
    assert np.sum(~b.role)==4626 and len(np.unique(b.t[~b.role]))==131
    assert np.sum(~b.role&b.active)==2748 and np.sum(~b.role&b.weak)==1872
    b.end=b.year[b.q];b.h=b.group[b.q];b.links=np.zeros((len(b.t),4),bool)
    for y,p in enumerate(hist.dated,2021):
        k=(b.end==y)
        np.testing.assert_array_equal(np.isin(b.t[k],p['risk']),~b.role[k])
        keep=k&~b.role
        b.links[keep]=p['link'][np.searchsorted(p['risk'],b.t[keep])]
    b.new=np.flatnonzero(~b.role);b.old=np.flatnonzero(b.role)
    b.na=(b.active&~b.role);b.nw=b.weak&~b.role
    b.i=b.q[b.new];b.tn=b.t[b.new]
    b.resident=(hist.known[b.q]==b.t[:,None])
    assert not b.resident[b.new].any()
    b.base=counts(b,b.resident)
    return b

def counts(b,match):
    n=len(b.year);pos=b.count>0
    x=np.zeros((n,10),dtype='i1');w=np.zeros_like(x)
    r,c=np.nonzero(match)
    assert len(r)==len(np.unique(b.q[r]*10+c))
    x[b.q[r],c]=b.active[r]
    w[b.q[r],c]=b.weak[r]
    assert not (w&x).any()
    ap=np.sum(x*np.cumsum(x,axis=1)/np.arange(1.,11.),axis=1)/np.maximum(1,b.count)
    return NS(a=x,w=w,ap=ap,map10=ap[pos].mean(),gain=x.sum(1)/np.maximum(1,b.count))

def header(base,extended,mode):
    p=ROOT/(base+('Plus' if extended else ''))/mode
    r=p/'issued.json'
    h=json.loads(r.read_bytes())
    assert not h['later_labels']and h['sign_cutoff']==2020 and h['mode']==mode and h['code']==ISSUE
    assert sha(p/'calibration.json')==h['prices']
    return p,h,sha(r)

def diff(x,g):
    n=len(x);labels,ix,c=np.unique(g,return_inverse=True,return_counts=True)
    ix=ix.ravel();mu=x.mean()
    v=np.bincount(ix,weights=x)
    se=np.sqrt(np.sum((v-mu*c)**2)*len(c)/(len(c)-1))/n
    return mu,mu-1.96*se,mu+1.96*se,len(c),np.min((v.sum()-v)/(n-c)),int(np.sum(v>0)),int(np.sum(v<0))

def sparse_stats(flag,mask,t,g):
    z=t[mask]
    n=np.unique(z).size
    count=np.bincount(z)
    hits=np.bincount(z,weights=flag[mask],minlength=len(count))
    return dict(active=int(hits.sum()),targets=int((hits>0).sum()),denominator=n,
                macro=float(np.mean(hits[count>0]/count[count>0])),
                excluding_best=int(hits.sum()-hits.max()),
                families=int(np.unique(g[mask&flag]).size),worst_omission=int(hits.sum()-np.bincount(
                    np.unique(g[mask],return_inverse=True)[1].ravel(),weights=flag[mask]).max()))
def details(h,b,layout,method,orders,mode,proposals,ceilings=None,values=None):
    result=[]
    rankings={}
    assert orders.shape==(len(b.year),32)
    hits=np.zeros((len(b.t),32),bool)
    hits[b.new]=orders[b.i]==b.tn[:,None]
    for depth in [1,3,10,32]:
        yes=hits[:,:depth].any(1)
        item=sparse_stats(yes,b.na,b.t,b.family)
        ranks=dict(layout=layout,assignment=mode,method=method,depth=depth,weak=int((yes&b.nw).sum()),
             active_2021=int((yes&b.na&(b.end==2021)).sum()),
             active_2022=int((yes&b.na&(b.end==2022)).sum()),
             active_2023=int((yes&b.na&(b.end==2023)).sum()),**item)
        result.append(ranks)
        if depth==10:rankings['capture']=yes[b.na].astype('d')
    if proposals is None:return result,[],rankings,[]
    eligible=np.ones(len(b.year),bool)
    candidate=orders[:,0]
    other=b.t==candidate[b.q]
    assert not np.any(other&b.role)
    assert not (h.known==candidate[:,None]).any()
    prices=[('forced',eligible)]
    if values is not None:
        pa,pw,oa,ow=values
        for scale in [.5,1.,2.,6.]:
            prices.append(('yield_'+str(scale),(pa>=scale*oa)))
            prices.append(('utility_'+str(scale),(pa-.35*pw>=scale*np.maximum(oa-.35*ow,0.))))
        prices.append(('confident',(pa>=oa)&(pa>=.05)&(pa>2.*pw)))
    alternative=b.resident.copy()
    alternative[:,9]=other
    after=counts(b,alternative)
    pos=b.count>0
    addition=(after.a[:,9]-b.base.a[:,9]).astype(int)
    less=(after.w[:,9]-b.base.w[:,9]).astype(int)
    changed=(after.ap-b.base.ap)
    tests=[]
    for rule,take in prices:
        v=changed[pos]*take[pos]
        delta,lo,hi,clusters,leave,yes,no=diff(v,b.group[pos])
        activated=take[b.q]&other
        gained=int(np.sum(activated&b.na))
        lost=int(b.base.a[take,9].sum())
        assert (take*addition).sum()==gained-lost
        assert abs((b.base.ap+changed*take)[pos].mean()-b.base.map10-delta)<1.e-10
        entry=dict(layout=layout,assignment=mode,method=method,rule=rule,
              admitted=int(take.sum()),admit_active=gained,admit_weak=int((activated&b.nw).sum()),
              displaced_active=lost,displaced_weak=int(b.base.w[take,9].sum()),
              net=gained-lost,net_weak=int(less[take].sum()),active10=int(b.base.a.sum()+gained-lost),
              weak10=int(b.base.w.sum()+less[take].sum()),map10=b.base.map10+delta,delta=delta,
              lo=lo,hi=hi,groups=clusters,minimum=leave,up=yes,down=no,
              targets=int(np.unique(b.t[activated&b.na]).size),families=int(np.unique(b.family[activated&b.na]).size))
        tests.append(entry)
        if rule in ('forced','utility_1.0','yield_1.0'):
            rankings[rule]=v
    strat=[]
    for label,mask in [('verified_sequence',b.mapped),('unavailable',~b.mapped),('no_structure',~b.pdb.astype(bool)),
                       ('no_domain',~b.links[:,0]),('no_links',~b.links.any(1)),('novel',~b.dated)]:
        for k,count in [('active',b.na),('weak',b.nw)]:
            scope=mask&count
            strat.append(dict(layout=layout,assignment=mode,method=method,outcome=k,subgroup=label,n=int(scope.sum()),
                       at1=int((scope&hits[:,0]).sum()),at10=int((scope&hits[:,:10].any(1)).sum()),
                       at32=int((scope&hits.any(1)).sum()),at128=int((scope&ceilings).sum())))
    return result,tests,rankings,strat

def main(study,label):
    started=time.monotonic()
    declaration={(m,x):header(study,x,m) for m,x in VIEWS}
    # All 8 prospective bundles must be present before loading evaluation outcomes.
    h=historical()
    b=outcomes(h)
    print('BASE',b.base.map10,b.base.a.sum(),b.base.w.sum(),flush=True)
    initial={}
    for j,m in enumerate(h.arms):
        order=np.concatenate([a['ids'][:,j,:32]for a in h.dated])
        initial[m]=details(h,b,'previous',m,order,'XIX',None)
    assert int(initial['combined'][2]['capture'].sum())==75
    def bundle(pair):
        mode,extra=pair
        p,card,digest=declaration[pair]
        layout='expanded' if extra else 'matched'
        packets=[arr(p/f'{y}.npz',card['years'][str(y)]['file']) for y in range(2021,2024)]
        def matrix(k):return np.concatenate([part[k]for part in packets])
        years=matrix('row')
        np.testing.assert_array_equal(years,h.row)
        np.testing.assert_array_equal(matrix('resident'),h.known)
        roster=matrix('nominations')
        assert roster.shape==(60751,128) and (np.diff(np.sort(roster,axis=1),axis=1)>0).all()
        for y,a in enumerate(packets,2021):
            assert np.isin(a['nominations'],h.dated[y-2021]['risk']).all()
        ceilings=np.zeros(len(b.q),bool)
        ceilings[b.new]=(roster[b.i]==b.tn[:,None]).any(1)
        depth=[dict(layout=layout,assignment=mode,method='union128',depth=128,
            weak=int((ceilings&b.nw).sum()),active_2021=int((ceilings&b.na&(b.end==2021)).sum()),
            active_2022=int((ceilings&b.na&(b.end==2022)).sum()),active_2023=int((ceilings&b.na&(b.end==2023)).sum()),
            **sparse_stats(ceilings,b.na,b.t,b.family))]
        ctrl={'union128':{'capture':ceilings[b.na].astype('d')}}
        prev=(matrix('known_active')[:,9],matrix('known_weak')[:,9])
        scores=[];split=[]
        for key in packets[0]['methods'].tolist():
            loc=matrix(key)
            assert np.all(np.diff(np.sort(loc,axis=1).astype('i4'),axis=1)>0)
            ordered=np.take_along_axis(roster,loc,axis=1)
            price=matrix(key+'_utility')
            assert np.isfinite(price).all()
            seq,entries,metrics,sub=details(h,b,layout,key,ordered,mode,True,
                                           ceilings,(price[:,0],price[:,1],*prev))
            depth.extend(seq);scores.extend(entries);ctrl[key]=metrics;split.extend(sub)
        print('REVIEW',layout,mode,depth[0]['active'],max(a['active']for a in depth if a['depth']==10),
              max(a['net']for a in scores),flush=True)
        return layout,mode,depth,scores,ctrl,split
    with ThreadPoolExecutor(max_workers=min(int(os.environ['THREADS']),len(VIEWS)))as executor:
        sets=list(executor.map(bundle,VIEWS))
    depth=[v for pair in initial.values()for v in pair[0]]
    priced=[];signed=[];strata=[]
    registry={}
    for layout,mode,d,s,contrasts,split in sets:
        registry[layout,mode]=contrasts
        depth.extend(d);priced.extend(s);strata.extend(split)
    for (layout,mode),data in registry.items():
        if mode!='aligned':continue
        for key,terms in data.items():
            for metric,actual in terms.items():
                for target in ['reassigned','early','sequence','structure','null_region','previous']:
                    if target=='previous':
                        if metric!='capture':continue
                        baseline=initial['combined'][2][metric]
                    else:
                        if (layout,target)not in registry:continue
                        baseline=registry[layout,target][key][metric]
                    for typ,groups in [('chemistry',b.h[b.na]),('family',b.family[b.na]),('receptor',b.t[b.na])]:
                        if metric!='capture':
                            if typ!='chemistry':continue
                            groups=b.group[b.count>0]
                        v=actual-baseline
                        value,lo,hi,n,drop,up,down=diff(v,groups)
                        signed.append(dict(layout=layout,method=key,metric=metric,contrast=target,cluster=typ,
                          cases=len(v),estimate=actual.mean(),control=baseline.mean(),delta=value,
                          low=lo,high=hi,groups=n,minimum=drop,up=up,down=down))
    dest=ROOT/label;dest.mkdir(exist_ok=True,parents=True)
    documents={k+'.tsv':write(dest/(k+'.tsv'),v)for k,v in [('nomination',depth),('competition',priced),
               ('contrasts',signed),('subsets',strata)]}
    sig=dict(previous=SET,evaluation=EVENT,fit=ISSUE,code=sha(Path(__file__)),study=study,labels='development',
             inputs={m+('_extra' if x else ''):a[2]for (m,x),a in declaration.items()},
             base=dict(queries=60751,positives=48022,active=int(b.active.sum()),weak=int(b.weak.sum()),
                      new_active=int(b.na.sum()),new_weak=int(b.nw.sum()),map10=b.base.map10,
                      known_active=int(b.base.a.sum()),known_weak=int(b.base.w.sum())),
             elapsed=round(time.monotonic()-started,2),tables=documents,job=os.environ['PBS_JOBID'])
    path=dest/'verified.json';path.write_text(json.dumps(sig,sort_keys=True,indent=1,allow_nan=False)+'\n')
    print('VERIFIED',sha(path))
if __name__=='__main__':main(*sys.argv[1:])
