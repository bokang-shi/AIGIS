"""Independent receptor nomination checks after sealed, role-specific scoring."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,csv,json,os,re
import numpy as np
from threadpoolctl import threadpool_limits
import tail_results20 as old
import error_results20 as compressed
import chemical_issue20 as issue
from chemical_issue20 import io,live,demand,sig,sha

PREVIOUS='nErrIssue/470f777e0bd84134/346021.pbs-8'
OLD_PIN='bd8ddc20d5f6f22b00fd297e1cbd759a7bae2fae93039426e489cec40c91014e'
CHALLENGE=[('assigned','compressed'),('count','compressed_count'),('assigned96','compressed96'),
   ('rotated','compressed_rotated'),('rate','moments'),('assigned96','count96')]
COMPARISONS=[('assigned','rotated'),('assigned96','rotated96'),
             ('assigned','count'),('assigned96','count96'),
             ('assigned','assigned96'),('count','count96'),('rotated','rotated96'),
             ('assigned96','rate'),('rate','rarity'),('assigned','rarity'),
             ('assigned','competition'),('assigned','protein'),('assigned96','protein'),
             ('count','protein'),('rotated','protein'),('rate','protein')]


def receipt(label,pin):
    demand(re.fullmatch(r'nDualIssue[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',label),'Unexpected stage')
    d=io.HOME/label
    summary=io.note(d/'summary.json',pin)
    issued=io.note(d/'issued.json',summary['issued'])
    demand(all(summary[k]==v for k,v in issued.items())and not any(
     summary[k]for k in ('legacy','peer','measurements')) and
     summary['live']==sha(live.__file__)and summary['comparison']==issue.REFPIN and
     summary['orders']==list(live.ORDERS)and summary['fixed_nominees']==1759008,'Issue not sealed')
    q,fold,axis,modes,earlier,t=old.verify(issue.REFERENCE,issue.REFPIN)
    file=d/'orders.npz'
    demand(sha(file)==summary['packet'],'Unexpected signature')
    with np.load(file,allow_pickle=False)as z:
        for name,v in [('q',q),('eligible',axis),('fold',fold)]:
            np.testing.assert_array_equal(v,z[name])
        nominees=z['candidates']
        np.testing.assert_array_equal(earlier,nominees[:,:96])
        new={k:z[k]for k in live.ORDERS}
    modes["target_rotated"]=modes.pop("rotated")
    demand(not (set(new)&set(modes))and nominees.shape==(len(q),128),'Unmatched methods')
    for k in range(4):
        hit=fold==k
        z=summary['layout'][str(k)]
        demand(z['served']==hit.sum()and z['support']==(~hit).sum()and z['fold']==k
              and z['held']==sig(q[hit].astype('i8')) and z['candidates']==sig(nominees[hit])and
              all(sig(data[hit])==z['orders'][name] for name,data in new.items()),'Mismatched role')
    old_summary,old_q,old_k,old_axis,earlier,ids=compressed.receipt(PREVIOUS,OLD_PIN)
    for a,b in [(q,old_q),(fold,old_k),(axis,old_axis),(nominees[:,:96],ids[:,:96])]:
        np.testing.assert_array_equal(a,b)
    for tag,name in [('compressed','assigned'),('compressed_count','count'),
                     ('compressed96','assigned96'),('compressed_rotated','rotated'),
                     ('moments','rate')]:
        modes[tag]=earlier[name]
    return summary,q,fold,axis,{**modes,**new},nominees


def expansion(pop,nominees,answers):
    result=[]
    previous=nominees[:,:96]
    held=pop.y[np.arange(len(pop.n))[:,None],previous]
    present=(held>0).any(1)
    counts=pop.n
    for name in ('rate','assigned','count','rotated'):
        keys=nominees[:,live.core.coordinates(name)]
        offered=np.take_along_axis(pop.y,keys,axis=1)
        initial=answers['rarity'if name=='rate'else name+'96']
        issued=answers[name]
        labels=np.take_along_axis(pop.y,issued,axis=1)
        old=np.take_along_axis(pop.y,initial,axis=1)
        tail=(issued[:,:,None]==keys[:,None,96:]).any(2)
        addition=offered[:,96:]
        removed=~(initial[:,:,None]==issued[:,None,:]).any(2)
        demand(tail.sum()==removed.sum()or name=='rate','Unchanged rankings expected on common offers')
        for k,valid in [('all',np.ones(len(pop.n),bool)),('no_prior_hit',~present),
                         ('single_active',counts==1),('multiple_active',counts>1),
                         ('weak_only',(counts==0)&(pop.w>0))]:
            take=lambda event:int(event[valid].sum())
            positive=valid&(counts>0)
            row=dict(arm=name,subset=k,query_n=take(np.ones(len(valid),bool)),positive_n=int(positive.sum()),
              extra_active=take(addition>0),extra_weak=take(addition<0),extra_cells=take(np.ones_like(addition,bool)),
              rescue_queries=take(~present&(addition>0).any(1)),active_entered=take(tail&(labels>0)),
              weak_entered=take(tail&(labels<0)),unknown_entered=take(tail&(labels==0)),
              entries=take(tail),first_entries=take(tail[:,0]),first_active=take(tail[:,0]&(labels[:,0]>0)),
              recovered_queries=take(~present&(labels>0).any(1)),
              lost_active=take(removed&(old>0))if name!='rate'else 0,
              lost_weak=take(removed&(old<0))if name!='rate'else 0,
              lost_unknown=take(removed&(old==0))if name!='rate'else 0)
            result.append(row)
    return result


def main(label,pin):
    stage,q,fold,axis,methods,candidates=receipt(label,pin)
    e=old.import_prior()
    hold,keys,group,first=e.roster(io.HOME,old.EARLY,old.EARLY_SIGN)
    # No forecast or study head is fitted beyond this boundary.
    d,scorer,base,baseline,proof,ref=e.previous.forecasts(io.ROOT,e.LATE,e.LATE_DIGEST)
    n=len(q)
    for a,b in ((q,d['q'][:n]),(fold,d['fold'][:n]),(keys,d['q'][n:]),
        (group,d['fold'][n:]),(axis,hold),(methods['protein'],baseline['protein'])):
        np.testing.assert_array_equal(a,b)
    rows=[];roles=[];pairs=[];subsets=[];coverage=[];movement=[]
    threads=int(os.environ['THREADS'])
    for clock,l in [('late',n),('pooled',n+len(keys))]:
        p=scorer.population(d,np.arange(l),axis)
        if clock=='late':
            for arm in ('rate','assigned','rotated'):
                for row in old.coverage(p,candidates[:,live.core.coordinates(arm)]):
                    coverage.append(dict(arm=arm,**row))
            movement=expansion(p,candidates,methods)
        programs={k:np.concatenate([z,first['protein']])[:l]for k,z in methods.items()}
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
        with ThreadPoolExecutor(max_workers=min(threads,len(COMPARISONS)))as pool:
            for rows2 in pool.map(delta,COMPARISONS+CHALLENGE[:-1]+[tuple("target_rotated"if a=="rotated"else a for a in pair)for pair in old.PAIRS]):pairs.extend(rows2)
    read=io.note(io.HOME/old.OLD_READ/'summary.json',old.PRIOR)
    tab=io.HOME/old.OLD_READ/'metrics.tsv'
    demand(sha(tab)==read['tables']['metrics'],'Baseline mismatch')
    with tab.open()as fd:
        refrow=next(v for v in csv.DictReader(fd,delimiter='\t')
                   if v['method']=='protein'and v['clock']=='pooled')
    item=next(v for v in rows if v['method']=='protein'and v['clock']=='pooled')
    demand(all(str(x)==refrow[k]for k,x in item.items()),'Changed readout')
    dst=scorer.destination()
    tables={name:scorer.write(dst,name,data)for name,data in
            [('metrics',rows),('folds',roles),('paired',pairs),('pool',coverage),
             ('extension',movement),('subsets',subsets)]}
    summary=dict(tables=tables,script=sha(__file__),plan=sha(issue.RECIPE),issued=pin,fit=stage['training'],
        packet=stage['packet'],carrier=old.PRIOR,previous=issue.REFPIN,weights=stage['weights'],
        methods=list(methods),role_count=4,earlier=old.EARLY_SIGN,measures='development only',
        scope=[18323,3518],alerts=[1,14],compressed=OLD_PIN,tuned_here=False)
    print('Kernel readout',io.save(dst/'summary.json',summary),flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main(*sys.argv[1:])

