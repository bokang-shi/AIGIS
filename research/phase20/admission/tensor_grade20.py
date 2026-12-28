"""Read the sealed comparisons under the prior family, assay and eligibility contracts."""
from types import SimpleNamespace as NS
import sys,os,gc,csv
import numpy as np
import tensor_issue20 as issue
from tensor_issue20 import source,v,REGIMES,HOME,CACHE,ARMS,c
import family_metrics20 as met
import paired_assess20 as bench
FILES=issue.FILES+('TENSOR_READ.md','family_metrics20.py','paired_assess20.py','tensor_grade20.py')
OUT=HOME/'study'
NAMES=ARMS+tuple(f'recipient{i+1}'for i in range(v.DRAWS))
def check(stamps):
    assert len(stamps)==len(REGIMES)==13
    parents={}
    for tag,pin in zip(REGIMES,stamps):
        h=c.note(HOME/(tag+'.json'),pin)
        if h['assessment']or h['files']!=c.code(issue.FILES)or h['tag']!=tag or h['pilot']!=v.PILOT:
            raise ValueError('incorrect receiver')
        if tuple(h['arms'])!=ARMS or h['evidence']['replay']>1.e-10:raise ValueError('scores')
        for k,item in h['audit']['equations'].items():
            assert item[0]['relative']<5.e-6 and item[1]<1.e-8
        c.pin(HOME/(tag+'.npz'),h['evidence']['order'])
        parents[tag]=h
    return parents
def read(tag,h):
    out=c.read(HOME/(tag+'.npz'))
    if {k:c.sig(x)for k,x in out.items()}!=h['evidence']['fields']:raise ValueError('signed packet')
    return NS(**out)
def marker(frame,selection,regime,ev,mask,item,targets,b):
    ids=item.held
    use=ev.t[np.isin(ev.t,ids)]
    c.eq(np.unique(use),np.unique(frame['t']))
    position=np.searchsorted(item.q,frame['q'])
    target=np.searchsorted(ids,frame['t'])
    c.eq(position,np.searchsorted(item.q,frame['q']))
    c.eq(item.q[position],frame['q']);c.eq(ids[target],frame['t'])
    answer=item.sign[:,position,target].astype('f').T
    other=np.column_stack([item.sign[0,position,order[target]]for order in item.test])
    frame['conditional']=np.column_stack((answer,other))
    assert frame['score'].shape==frame['conditional'].shape and np.isfinite(frame['conditional']).all()
    assert np.isfinite(frame['score']).all()
    if not np.all((frame['conditional']>=0)&(frame['conditional']<=1)):
        raise ArithmeticError('invalid conditional')
def reindex(x,priority):
    order=[ARMS.index(k)for k in priority]
    ids=np.r_[order,np.arange(len(ARMS),len(NAMES))].astype('i4')
    return NS(**{name:val[:,ids]if name in ('full','restricted','score','conditional')else val
               for name,val in vars(x).items()})
def union(s,b,regime,role,records,shifts,trials,tables):
    common=dict(regime=regime,section=role)
    x=met.collapse(records,trials)
    assert len(x.y)==len(np.unique(x.q.astype('i8')*c.S+x.t))
    ch=met.collapse(shifts,trials)
    tables['effects'].extend(met.measured_cost(b,ch,np.tile(s['q'],len(trials)),ARMS,common))
    coverage,dif=met.recovery(x,NAMES,ARMS,common)
    tables['hits'].extend(coverage);tables['comparisons'].extend(dif)
    structural=('cavity','random_region')
    priority=tuple([*structural,*[k for k in ARMS if k not in structural]])
    y=reindex(x,priority)
    _,region=met.recovery(y,priority,priority,common)
    tables['comparisons'].extend(z for z in region if z['control']=='random_region')
    for head in ('score','conditional'):
        both=dict(**common,head=head)
        q=NS(**vars(x));q.score=getattr(q,head)
        v,z=met.paired_sign(q,NAMES,ARMS,both)
        tables['choice'].extend(v);tables['control'].extend(z)
        u=NS(**vars(y));u.score=getattr(u,head)
        _,z=met.paired_sign(u,priority,priority,both)
        tables['control'].extend(k for k in z if k['control']=='random_region')
    if role=='small':
        for t in np.unique(x.t):
            sel=x.t==t
            ids=x.y[sel]>0
            record=dict(**common,target=int(s['target'][t]),component=int(s['component'][t]),
                        partition=int(s[regime][t]),measured=int(sel.sum()),active=int(ids.sum()),
                        weak=int((~ids).sum()),sources=len(np.unique(x.g[sel])))
            for key,fld in [('full',x.full),('restricted',x.restricted)]:
                hits=fld[sel]>0
                for j,name in enumerate((*ARMS,'recipient_average')):
                    values=hits[:,j]if j<len(ARMS)else hits[:,j:].mean(1)
                    record[key+'_'+name+'_positive']=float(values[ids].sum())
                    record[key+'_'+name+'_weak']=float(values[~ids].sum())
            tables['targets'].append(record)
        for r in coverage:
            if r['arm']in ARMS:c.log('TENSOR MEMBERS',regime,r['scope'],r['arm'],r['held_active'],
                 r['held_weak'],r['targets'],r['families'],round(r['held_ap'],7))

def all_cases(h,b,s,events,tables):
    packet=read('all',h)
    c.eq(packet.q,s['q']);c.eq(packet.eligible,s['target'])
    c.eq(packet.full,packet.restricted)
    # Retain score order without expanding a multi-gigabyte float64 stack.
    profile=c.pin(CACHE/'all.npz',h['evidence']['profile'])
    q=np.searchsorted(packet.q,events.q);c.eq(packet.q[q],events.q)
    axis=packet.eligible
    n=len(packet.q)
    values=[]
    for term in ('forecast','sign'):
        with np.load(profile,allow_pickle=False)as d:z=d[term]
        if z.shape!=(len(ARMS),n,c.S):raise ValueError('axis shape')
        if term=='forecast':
            for j in range(len(ARMS)):
                for i in range(0,n,512):
                    rows=slice(i,i+512)
                    c.eq(axis[v.top(z[j,rows])],packet.full[j,rows])
        values.append(z[:,q,events.t].astype('f').T)
        del z
    direct=bench.values(b,packet.q,packet.direct)
    for j,name in enumerate(ARMS):
        x=bench.values(b,packet.q,packet.full[j])
        tables['complete'].append(bench.compare(b,packet.q,x,direct,name,'private_donors','later'))
    data=NS(q=events.q,g=events.g,t=events.t,y=events.y,component=s['component'][events.t],
            role=np.zeros(len(q),'i4'))
    for name,scores in zip(('score','conditional'),values):
        for criterion,key in (('molecule',data.q),('receptor',data.t),('receptor_group',data.g.astype('i8')*c.S+data.t)):
            z=met.conditional(key,data.y,scores)
            ids,at=np.unique(key,return_index=True)
            rows=at[np.searchsorted(ids,z.group)]
            blocks=(data.g if criterion=='molecule'else data.component)[rows]
            for j,arm in enumerate(ARMS):
                a=z.values[:,j]
                r=dict(head=name,panel=criterion,arm=arm,units=len(rows),pairs=int(z.weights.sum()),
                     weighted=float(np.average(a,weights=z.weights)))
                r.update(met.interval(a,blocks,'macro'))
                r.update(met.interval(a-z.values[:,ARMS.index('private')],blocks,'delta_private'))
                tables['complete_sign'].append(r)

def main(stamps):
    if (OUT/'assessment.json').exists():raise FileExistsError(OUT)
    parents=check(stamps)
    met.fixture()
    h,s=source.bio.records()
    b=bench.bank()
    ev=met.events(b,s)
    available=s['scored'][ev.t]
    support=np.zeros(c.S,'i4')
    tables={name:[]for name in ('effects','hits','comparisons','choice','control','targets','complete','complete_sign')}
    for regime in ('family','protein'):
        records=[];deltas=[]
        for fold in range(6):
            tag=regime+str(fold)
            item=read(tag,parents[tag])
            part=met.packet_members(b,ev,s,regime,fold,item,support,ARMS)
            marker(part,fold,regime,ev,available,item,s['target'],b)
            records.append(part)
            deltas.append(met.change(b,item))
            c.log('TENSOR SCORES',tag,len(part['q']),len(np.unique(part['t'])))
            del item
            gc.collect()
        actual=met.collapse(records)
        c.eq(np.sort(actual.q.astype('i8')*c.S+actual.t),np.sort((ev.q.astype('i8')*c.S+ev.t)[available]))
        for scope,roles in [('small',list(range(1,6))),('large',[0]),('all',list(range(6)))]:
            union(s,b,regime,scope,records,deltas,roles,tables)
    all_cases(parents['all'],b,s,ev,tables)
    digests={}
    for name,rows in tables.items():
        if not rows:raise ValueError('empty table '+name)
        path=OUT/(name+'.tsv')
        digest=bench.table(path,rows)
        with c.pin(path,digest).open('r',encoding='utf8',newline='')as stream:
            assert sum(1 for _ in csv.DictReader(stream,delimiter='\t'))==len(rows)
        digests[name]=digest
    lock=c.save(OUT/'assessment.json',dict(files=c.code(FILES),evidence=stamps,readout=digests,
       historical=source.HISTORY,eligibility=source.bio.REG,assessed=bench.MAIN,arms=ARMS,
       eligible=c.SIZE,denominator=int((b.n[s['q']]>0).sum()),active=int((ev.y[available]>0).sum()),
       weak=int((ev.y[available]<0).sum()),excluded=int((~available).sum())))
    c.log('TENSOR ASSESSED',lock)
if __name__=='__main__':
    with c.threadpool_limits(1):main(sys.argv[1:])
