"""Paired transfer audit for the two pre-2023-frozen retrieval models.

One report per query cohort plus a matched scaffold-removal contrast.
Order, feature and model proofs must agree before the assessment. The
calibration test, if requested, is a separate, later development study.
"""
from surface_assess22 import *
from receptor_clocks22 import resolve
from prospect_oppose22 import series

POLICIES=['Dated','Guard']
METHODS=['proximity','active','reported','broad','contacts','prior','expect',
         'distinct','penalized','message_real','message_wrong','message_short',
         'consensus','trust','joint_sign']

def seal(path,content):
    atomic(path,lambda stream:stream.write(gzip.compress(
        json.dumps(content,sort_keys=True,default=native,allow_nan=False).encode(),mtime=0)))
    return sha(path)

def novelty(d,b,year,bank):
    allow,_=choose(d,b,'dated')
    keep=resolve(b,allow[b.i]&(b.year<END))
    positive=keep[b.y[keep]>0]
    count=np.bincount(b.t[positive],minlength=S)
    label=bank.labels
    i,j=np.nonzero(label>0)
    least=np.full(bank.n,len(positive)+1,'i8')
    np.minimum.at(least,i,count[j])
    for low,high in ((0,5),(6,25),(26,100),(101,500),(501,len(positive))):
        tag='rare_'+str(low)
        bank.strata[tag]=(least>=low)&(least<=high)&bank.eligible
    if year==END:
        f=frame(d,END)
        tab=f.index
        old_raw=np.unique(b.group[np.intersect1d(np.unique(b.i[keep]),np.flatnonzero(b.available))])
        bank.strata.update(raw_debut=b.debut[tab]==END,unavailable=~b.available[tab],
             fresh_raw=b.available[tab]&~np.isin(b.group[tab],old_raw),
             familiar_raw=b.available[tab]&np.isin(b.group[tab],old_raw),
             shared_later=~series(d)[tab])
    return dict(history=digest(keep),eligible_observations=len(positive),active_support=digest(count),
        least=digest(least),count={k:dict(rows=int(q.sum()),positive=int((q&bank.eligible).sum()),
                      mixed=int((q&bank.mixed).sum()))for k,q in bank.strata.items()})

def scoresets(bank,items,threads):
    results={}
    for src,target,method in [('Dated','Guard',k)for k in METHODS]:
        a=items[src].metrics[method];b=items[target].metrics[method]
        delta=difference(bank,a,b,True)
        for tag,mask in [('all',np.ones(bank.n,bool)),*list(bank.strata.items())]:
            keep=bank.mixed&mask
            if keep.any():
                delta[tag]['uncensored']=group_paired(items[src].uncensored[method],items[target].uncensored[method],bank,keep)
        results[method]=delta
    pairs=['Dated_'+k+'__Guard_'+k for k in ('active','broad','expect','message_real','joint_sign')]
    union={name+'_'+k:v for name,item in items.items()for k,v in item.metrics.items()}
    out={}
    for key,group in bank.clusters.items():
        if key=='library':continue
        out[key]=draws(bank,group,pairs,union,min(threads,10),4096)
    return dict(contrasts=results,bootstrap=out)

def run_cohort(d,year,root,temp,threads):
    # Check and timestamp both competing lists before grading either.
    claims={}
    for mode in POLICIES:
        store=root/(mode+str(year));store.mkdir(exist_ok=True)
        assay=calendar(d,year,mode)
        marks=network(assay.graph);forecast=suggest(assay,marks,year,d)
        registration,doc=register(d,year,mode,forecast,assay,marks,store)
        archive=temp/(mode+str(year)+'.npz')
        atomic(archive,lambda f:np.savez(f,**forecast.signals))
        meta=dict(proof=registration,digest=sha(archive),raw=assay.proof['info'],quality=doc['surfaces'])
        record(store/'scores.json',meta)
        if mode=='Dated':
            ref=doc['net']
        else:assert doc['net']==ref
        claims[mode]=dict(header=sha(store/'scores.json'),seal=registration)
        del forecast,assay,marks
        gc.collect()
    bank=evaluate_bank(d,year)
    b=reopen_rows(d)
    support=novelty(d,b,year,bank)
    del b
    items={};out={}
    for mode,proof in claims.items():
        store=root/(mode+str(year))
        manifest=store/'scores.json';assert sha(manifest)==proof['header']
        meta=json.loads(manifest.read_bytes())
        scores=data(temp/(mode+str(year)+'.npz'),meta['digest'],meta['quality'])
        for k,v in scores.items():assert digest(v)==meta['quality'][k]
        contract=store/'sealed.json';assert sha(contract)==meta['proof']==proof['seal']
        doc=json.loads(contract.read_bytes())
        order=data(store/'orders.npz',doc['output'],[*doc['orders'],'axis','index'])
        EQ(order.pop('index'),frame(d,year).index);EQ(order.pop('axis'),d.axis)
        for k,a in order.items():assert digest(a)==doc['orders'][k]
        # Nomination sets are taken from the registered, outcome-free
        # projection. The already recorded orders are not regenerated.
        home,_=folder(doc['origin']['tag'])
        x=data(home/'nominations.npz',doc['origin']['registration'],['source','axis','index'])
        EQ(x['index'],frame(d,year).index);EQ(x['axis'],d.axis)
        field=NS(screen=x['source'],unambiguous=bank.strata.get('raw_debut'))
        issue=NS(orders=order,signals=scores,origins=doc['branches'],offers={})
        quality=quantify(d,year,field,issue,threads)
        table,labels=full_pairs(bank,scores)
        assert labels==quality['preference']
        sample={k:score(bank,order[k])for k in METHODS}
        items[mode]=NS(metrics=sample,uncensored=table)
        filename=root/(mode+str(year)+'.json.gz')
        out[mode]=seal(filename,dict(sealed=proof['seal'],proof=doc,readout=quality))
        log('result',mode,year,out[mode],*[round(quality['table'][k]['map10'],6)for k in ('active','expect','message_real')])
        del issue,field,order,scores
        gc.collect()
    matched=scoresets(bank,items,threads)
    return dict(year=year,subsets=support,documents=out,comparison=matched,headers=claims,
        extracted=digest(bank.labels),label=LATER if year==FUTURE else frame(d,year).control)

def main():
    p=argparse.ArgumentParser();p.add_argument('years',type=int,nargs='+')
    args=p.parse_args();torch.set_num_threads(1)
    root,temp=folder(os.environ['UNIT'])
    for path in (root,temp):path.mkdir(exist_ok=True,parents=True)
    d=registered();threads=int(os.environ['THREADS'])
    results={};receipts={}
    with threadpool_limits(limits=1,user_api='blas'):
        for year in args.years:
            assert year in [END,FUTURE]
            results[str(year)]=run_cohort(d,year,root,temp,threads)
            receipt=root/('difference'+str(year)+'.json.gz')
            receipts[str(year)]=seal(receipt,results[str(year)])
            log('matched',year,receipts[str(year)])
    doc=dict(seals=receipts,models=POLICIES,calendar=d.pin,release=os.environ['REL'],
             job=os.environ['PBS_JOBID'],program=sha(Path(__file__)),study=sha(Path(__file__).with_name('surface_assess22.py')))
    path=root/'receipt.json'
    record(path,doc);log('complete',sha(path))
if __name__=='__main__':main()
