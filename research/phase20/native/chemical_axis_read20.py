"""Frozen receptor-channel readout on the later chemistry only."""
from concurrent.futures import ThreadPoolExecutor
import csv,os,sys,re
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_axis_issue20 as issue
import tail_results20 as old
from chemical_axis_issue20 import service,axes,io,demand,sha,sig

PREVIOUS='nDualRead/07a961e9964d9584/346205.pbs-8'
ORIGINAL_PIN='88e7d7e27e067b85243f28d7499070b6dbcbeffcf127ac429166d493ba3e4306'
MATCHES=[('annotated','permuted'),('aligned','shuffled'),('annotated','direct'),
         ('assay','direct'),('aligned','assay'),('retained','direct'),
         ('retained','aligned'),('retained','assay'),('aligned','direct'),('aligned','annotated')]
PAIRS=[(a+w,b+w)for w in ('','96')for a,b in MATCHES]+[(a,a+'96') for a in axes.AXES]


def receipt(label,pin):
    demand(re.fullmatch(r'nAxisIssue[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',label),'Wrong issuer')
    folder=io.HOME/label
    item=io.note(folder/'summary.json',pin)
    issued=io.note(folder/'issued.json',item['sealed'])
    demand(all(item[k]==v for k,v in issued.items())and not any(item[k]for k in('legacy','labels','earlier'))
      and item['channels']==axes.AXES and item['script']==sha(issue.__file__) and
      item['plan']==sha(axes.PLAN) and item['service']==sha(service.__file__) and
      item['previous']==issue.PREVIOUS and item['reproduction']['offers']==0 and
      not any(item['reproduction']['changed'].values()),'Different release')
    original=io.note(io.HOME/PREVIOUS/'summary.json',ORIGINAL_PIN)
    demand(original['issued']==item['previous']and original['scope']==[18323,3518],'Comparator')
    file=folder/'orders.npz'
    demand(sha(file)==item['written'],'Edited receiver output')
    with np.load(file,allow_pickle=False)as f:
        data=dict(f)
    demand({key:sig(z)for key,z in data.items()}==item['keys'],'Corrupt data')
    axis=data['eligible']
    np.testing.assert_array_equal(data['q'],np.delete(np.arange(18324),15874))
    nominees={}; ranks={}
    for role in range(4):
        r=item['fields'][str(role)]
        mask=data['fold']==role
        demand(r['approved']==mask.sum() and r['held']==sig(data['q'][mask].astype('i8'))and
               r['examples']==4,'Role assignment')
    for arm in axes.AXES:
        targets=data['offers_'+arm]
        v=data['logits_'+arm]
        for name,n in [(arm,112),(arm+'96',96)]:
            pool=nominees[name]=targets[:,:n]
            ranks[name]=data[name]
            np.testing.assert_array_equal(data[name],np.take_along_axis(pool,service.select(v[:,:n]),axis=1))
            demand((np.diff(np.sort(pool),axis=1)>0).all()and np.isin(pool,axis).all(),'Support mismatch')
        for role in range(4):
            r=item['fields'][str(role)]
            mask=data['fold']==role
            demand(r['nominees'][arm]==sig(targets[mask]) and r['scores'][arm]==sig(v[mask])and
             r['answers'][arm]==sig(data[arm][mask])and r['answers'][arm+'96']==sig(data[arm+'96'][mask]),
             'Role-specific score change')
    return item,data['q'],data['fold'],axis,ranks,nominees


def changes(p,methods,candidates,pair):
    after,before=pair
    move=dict(method=after,reference=before)
    for tag,a,b in [('gained',after,before),('lost',before,after)]:
        old=methods[b]
        new=methods[a]
        # Own returned actives that were unavailable even to an oracle on the other candidate pool.
        removed=~(new[:,:,None]==old[:,None,:]).any(2)
        exclusive=~(new[:,:,None]==candidates[b][:,None,:]).any(2)
        marked=np.take_along_axis(p.y,new,axis=1)
        demand(not (exclusive&~removed).any(),'Historical offer vanished')
        for block,mask in [('total',removed),('exclusive',exclusive)]:
            for label,hit in [('active',marked>0),('weak',marked<0),('unknown',marked==0)]:
                move[f'{tag}_{block}_{label}']=int(np.sum(mask&hit))
                move[f'{tag}_{block}_{label}1']=int(np.sum(mask[:,0]&hit[:,0]))
    return move


def main(label,pin):
    stage,q,fold,axis,methods,candidates=receipt(label,pin)
    e=old.import_prior()
    hold,keys,group,first=e.roster(io.HOME,old.EARLY,old.EARLY_SIGN)
    # No forecast or study head is fitted beyond this boundary.
    d,scorer,base,baseline,proof,ref=e.previous.forecasts(io.ROOT,e.LATE,e.LATE_DIGEST)
    n=len(q)
    for a,b in ((q,d['q'][:n]),(fold,d['fold'][:n]),(keys,d['q'][n:]),
        (group,d['fold'][n:]),(axis,hold)):
        np.testing.assert_array_equal(a,b)
    rows=[];roles=[];pairs=[];subsets=[];coverage=[];movement=[]
    threads=int(os.environ['THREADS'])
    for clock,l in [('late',n)]:
        p=scorer.population(d,np.arange(l),axis)
        if clock=='late':
            for arm,nominees in candidates.items():
                for row in old.coverage(p,nominees):
                    coverage.append(dict(arm=arm,**row))
            movement=[changes(p,methods,candidates,compare)for compare in PAIRS]
        programs=methods
        def analyse(key):
            y=scorer.measures(p,programs[key])
            row=dict(clock=clock,method=key,**scorer.summary(p,y,np.ones(l,bool)))
            byrole=[dict(clock=clock,method=key,role=j,**scorer.summary(p,y,p.fold==j))for j in range(4)]
            sub=[dict(clock=clock,method=key,subset=name,**scorer.summary(p,y,mask))
                  for name,mask in [('single',p.n==1),('multiple',p.n>1),
                     ('weak_only',(p.n==0)&(p.w>0)),('mixed',(p.n>0)&(p.w>0))]]
            return key,y,row,byrole,sub
        estimates={}
        with ThreadPoolExecutor(max_workers=min(threads,len(programs)))as pool:
            for key,y,row,rs,slices in pool.map(analyse,programs):
                estimates[key]=y
                rows.append(row)
                roles.extend(rs)
                subsets.extend(slices)
        def delta(compare):
            a,b=compare
            rec=scorer.compare(p,programs[a],programs[b],estimates[a],estimates[b])
            r=rec['old_new_weak_unmeasured_active']
            return [dict(clock=clock,method=a,reference=b,metric=measure,
             lists=rec['changed_lists'],first=rec['changed_leader'],membership=rec['changed_sets'],
             affected_groups=rec['affected_groups'],weak_to_active=r[0][2],active_to_weak=r[2][0],
             unknown_to_active=r[1][2],active_to_unknown=r[2][1],**item)for measure,item in rec['paired'].items()]
        with ThreadPoolExecutor(max_workers=min(threads,len(PAIRS)))as pool:
            for rows2 in pool.map(delta,PAIRS):pairs.extend(rows2)

    previous=io.note(io.HOME/PREVIOUS/'summary.json',ORIGINAL_PIN)
    tab=io.HOME/PREVIOUS/'metrics.tsv'
    demand(sha(tab)==previous['tables']['metrics'],'Baseline mismatch')
    with tab.open()as fd:
        previous_rows=list(csv.DictReader(fd,delimiter='\t'))
    for width in ('','96'):
        old_row=next(r for r in previous_rows if r['clock']=='late' and r['method']=='assigned'+width)
        new_row=next(r for r in rows if r['clock']=='late' and r['method']=='retained'+width)
        demand(all(k=='method' or str(x)==old_row[k]for k,x in new_row.items()),'Changed control')
    dst=scorer.destination()
    tables={name:scorer.write(dst,name,data)for name,data in
            [('metrics',rows),('folds',roles),('paired',pairs),('pool',coverage),
             ('movement',movement),('subsets',subsets)]}
    summary=dict(tables=tables,script=sha(__file__),plan=sha(axes.PLAN),issued=pin,fit=stage['fit'],
        receipt=stage['sealed'],packet=stage['written'],previous=ORIGINAL_PIN,weights=stage['weights'],
        methods=list(methods),role_count=4,measures='development only',scope=18323,alerts=1,
        parity=stage['reproduction'],active_tuning=False)
    print('Ablation readout',io.save(dst/'summary.json',summary),flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main(*sys.argv[1:])
