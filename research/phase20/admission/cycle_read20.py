"""Measure the submitted CYCLE slates and contrasts. There is no fitting here."""
import csv,sys,gc
from types import SimpleNamespace as NS
import numpy as np
import cycle_issue20 as issue
from cycle_issue20 import ARMS,REGIMES,source,HOME,CACHE,frame,c,fit
import cycle_choice20 as choice
import family_metrics20 as met
from family_metrics20 import bench
FILES=issue.FILES+('paired_assess20.py','family_metrics20.py','cycle_choice20.py','CYCLE_TEST.md','cycle_read20.py')
NAMES=(*ARMS,*(f'recipient{i+1}' for i in range(24)))
OUT=HOME/'study'

def check(stamps):
    if len(stamps)!=len(REGIMES)or len(stamps)!=13:raise ValueError('roles')
    parents={}
    for i,(tag,pin)in enumerate(zip(REGIMES,stamps)):
        h=c.note(HOME/(tag+'.json'),pin)
        if h['role']!=tag or h['files']!=c.code(issue.FILES)or h['outcomes']:
            raise ValueError('source or partition')
        if h['prior']!=frame.PIN[i]or tuple(h['schema'])!=ARMS:raise ValueError('parent protocol')
        if h['drift'][:3]!=[0,0,0]or h['drift'][3]>2.e-6:raise ArithmeticError('baseline')
        c.pin(HOME/(tag+'.npz'),h['data'])
        parents[tag]=h
    return parents

def read(tag,h):
    d=c.read(c.pin(HOME/(tag+'.npz'),h['data']))
    if h['fields']!={name:c.sig(u)for name,u in d.items()}:raise ValueError('changed issue')
    for name in ('slope','forecast'):
        y=np.load(c.pin(CACHE/(tag+'_'+name+'.npy'),h['scratch'][name]),mmap_mode='r',allow_pickle=False)
        if y.shape!=(len(ARMS),c.SIZE,len(d['held']))or y.dtype!=np.float32:raise ValueError('shape')
        d[name]=y
    return NS(**d)

def sign_fields(item,f,controls=True):
    i=np.searchsorted(item.q,f['q'])
    j=np.searchsorted(item.held,f['t'])
    c.eq(item.q[i],f['q']);c.eq(item.held[j],f['t'])
    change=item.slope[:,i,j].T
    # Match the assigned target exactly for conditional scores as well as for
    # scores used to construct the top ten. Receiver permutation never refits.
    intercept=np.broadcast_to(item.alpha[j,None],change.shape)
    if controls:
        if len(item.test)!=24:raise ValueError('receiver controls')
        change=np.column_stack([change,*[item.slope[0,i,k[j]]for k in item.test]])
        intercept=np.column_stack([intercept,*[item.alpha[k[j]]for k in item.test]])
    f['slope']=change
    f['conditional']=np.clip(change+intercept,.02,.98)
    if not np.all(change[:,ARMS.index('prior')]==0.):raise ArithmeticError('prior slope')
    for key in ('score','conditional','slope'):
        if not np.isfinite(f[key]).all()or f[key].shape!=change.shape:raise ValueError('scores')
    return f

def contrasts(x,out,meta,names):
    for head in ('slope','conditional','score'):
        scores=getattr(x,head)
        a,b=choice.contrast(x,scores,names,dict(**meta,head=head))
        out['sign'].extend(a);out['controls'].extend(b)
        out['quartets'].extend(choice.quartet(x,{arm:scores[:,j]for j,arm in enumerate(ARMS)},
                                              dict(**meta,head=head)))
        if head=='slope':
            for row in b:
                if row['panel']=='group'and row['control']=='matched_avg':
                    c.log('EXACT MARGINS',meta['regime'],meta['section'],row)

def detailed(x,s,out,meta):
    for t in np.unique(x.t):
        sel=x.t==t
        ids=x.y[sel]>0
        row=dict(**meta,target=int(s['target'][t]),component=int(s['component'][t]),
                 role=int(x.role[sel][0]),active=int(ids.sum()),weak=int((~ids).sum()),groups=len(np.unique(x.g[sel])))
        for key in ('full','restricted'):
            hit=getattr(x,key)[sel]>0
            for j,name in enumerate((*ARMS,'recipient_avg')):
                values=hit[:,j]if j<len(ARMS)else hit[:,j:].mean(1)
                row[key+'_'+name+'_active']=float(values[ids].sum())
                row[key+'_'+name+'_weak']=float(values[~ids].sum())
        out['targets'].append(row)

def merge(b,s,out,regime,records,changes):
    for section,roles in [('small',list(range(1,6))),('large',[0]),('all',list(range(6)))]:
        key=dict(regime=regime,section=section)
        x=met.collapse(records,roles)
        if len(x.q)!=len(np.unique(x.q.astype('i8')*c.S+x.t)):raise ValueError('duplicated labels')
        h=met.collapse(changes,roles)
        out['effects'].extend(met.measured_cost(b,h,np.tile(s['q'],len(roles)),ARMS,key))
        rows,diffs=met.recovery(x,NAMES,ARMS,key)
        out['hits'].extend(rows);out['comparisons'].extend(diffs)
        order=('cavity','random_region',*(k for k in ARMS if k not in ('cavity','random_region')))
        idx=[ARMS.index(k)for k in order]+list(range(len(ARMS),len(NAMES)))
        y=NS(**vars(x));y.full=x.full[:,idx];y.restricted=x.restricted[:,idx]
        _,region=met.recovery(y,order,order,key)
        out['comparisons'].extend(r for r in region if r['control']=='random_region')
        contrasts(x,out,key,NAMES)
        if section=='small':
            detailed(x,s,out,key)
            c.log('RECOVERED',regime,[(r['arm'],r['held_active'],r['held_weak'],r['targets'])
                for r in rows if r['scope']=='full'and r['arm']in ARMS])

def held(b,s,ev,out,parents):
    for regime in ('family','protein'):
        records=[];changes=[]
        for fold in range(6):
            tag=regime+str(fold)
            z=read(tag,parents[tag])
            part=met.packet_members(b,ev,s,regime,fold,z,np.zeros(c.S,'i4'),ARMS)
            records.append(sign_fields(z,part))
            under=NS(q=z.q,full=z.full,direct=z.full[ARMS.index('prior')])
            changes.append(met.change(b,under))
            c.log('RECEIVERS',tag,len(z.held),len(part['q']),len(np.unique(part['t'])))
            del part,z,under
            gc.collect()
        combined=met.collapse(records)
        allowed=s['scored'][ev.t]
        c.eq(np.sort(combined.q.astype('i8')*c.S+combined.t),np.sort((ev.q.astype('i8')*c.S+ev.t)[allowed]))
        merge(b,s,out,regime,records,changes)

def unpartitioned(b,s,ev,out,h):
    z=read('all',h)
    c.eq(z.held,np.arange(c.S));c.eq(z.q,s['q']);c.eq(z.eligible,s['target']);c.eq(z.full,z.restricted)
    for j in range(len(ARMS)):
        for start in range(0,c.SIZE,512):
            sl=slice(start,start+512)
            c.eq(z.eligible[issue.top(z.forecast[j,sl])],z.full[j,sl])
    q=np.searchsorted(z.q,ev.q)
    f=dict(q=ev.q,t=ev.t,g=ev.g,y=ev.y,role=np.zeros(len(ev.q),'i4'),component=s['component'][ev.t],
           score=z.forecast[:,q,ev.t].T)
    info=NS(**sign_fields(z,f,False))
    contrasts(info,out,dict(regime='registered',section='all'),ARMS)
    direct=bench.values(b,z.q,z.full[ARMS.index('prior')])
    for j,name in enumerate(ARMS):
        x=bench.values(b,z.q,z.full[j])
        out['complete'].append(bench.compare(b,z.q,x,direct,name,'prior','later'))

def main(pins):
    if (OUT/'assessment.json').exists():raise FileExistsError(OUT)
    met.fixture();check_count=choice.check()
    parents=check(pins)
    _,s=source.bio.records()
    b=bench.bank()
    ev=met.events(b,s)
    out={k:[]for k in ('hits','effects','comparisons','sign','controls','quartets','targets','complete')}
    held(b,s,ev,out,parents)
    unpartitioned(b,s,ev,out,parents['all'])
    files={}
    for k,rows in out.items():
        if not rows:raise ValueError('empty '+k)
        path=OUT/(k+'.tsv')
        files[k]=bench.table(path,rows)
        with c.pin(path,files[k]).open('r',encoding='utf8',newline='')as stream:
            if sum(1 for _ in csv.DictReader(stream,delimiter='\t'))!=len(rows):raise ValueError('short table')
    ok=s['scored'][ev.t]
    key=c.save(OUT/'assessment.json',dict(files=c.code(FILES),evidence=pins,readout=files,
        historical=source.HISTORY,eligibility=source.bio.REG,assessed=bench.MAIN,arms=ARMS,
        eligible=c.SIZE,denominator=int((b.n[s['q']]>0).sum()),active=int((ev.y[ok]>0).sum()),
        weak=int((ev.y[ok]<0).sum()),excluded=int((~ok).sum()),check=check_count,source=fit.ROSTER))
    c.log('INTERACTION ASSESSED',key)
if __name__=='__main__':
    with c.threadpool_limits(1):main(sys.argv[1:])
