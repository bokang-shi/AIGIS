"""Paired contrasts among signed, released and experimental Joint Prediction decisions."""
from measure import *
from chemical_ballot import route
BASE=T/'diversity'
METHODS=[f'digest_{k}' for k in (32749,92083,57347)]+[f'{h}_{k}' for h in ['fixed','thin'] for k in ['near','center','diverse','redundant']]
def load_orders(r):
    lock=note(BASE/'forecasts.json')
    assert lock['plan']==sha(HERE/'DIVERSITY_PLAN.md') and lock['data']==sha(BASE/'geometry.json')
    for f,k in lock['sources'].items():assert sha(HERE/f)==k
    assert set(METHODS)==set(lock['methods'])
    while_supplied=r.known[r.stable['reference'][:,0]]
    stats=[];graph={}
    for method in METHODS:
        n=note(BASE/(method+'.json'),lock['methods'][method])
        x=arrays(pin(BASE/(method+'.npz'),n['data']))
        for mode in ['tail','consensus']:
            val=r.stable['reference'].copy();val[x[mode+'_row']]=x[mode]
            masked=route(r.stable['reference'],r.stable[mode],val,r.known)
            assert np.array_equal(masked[~while_supplied],r.stable[mode][~while_supplied])
            if mode=='tail':assert np.array_equal(val[:,:5],r.stable['reference'][:,:5])
            for key,y in [('raw',val),('routed',masked)]:
                assert dig(y)==n['summary'][mode][key]
                graph[method,mode,key]=y
        for group,details in n['diagnostics'].items():
            stats.append({**dict(method=method,subset=group),**details,**n['caliper']})
    for key in ['consensus','tail']:
        assert np.array_equal(graph['fixed_near',key,'raw'],r.stable[key])
    return graph,stats
def comparison(a,x,b):
    d=brief(a,x,b)
    values=effect((x.ap-b.ap)[a.pos],a.component[a.pos])
    d.update({k:values[k] for k in ['lo','hi','improved','worse','unit_average','omitted_min','omitted_max']})
    j=np.unique(a.component,return_inverse=True)[1].ravel()
    delta=np.bincount(j,weights=x.active-b.active)
    d.update(active_omission_min=int(delta.sum()-delta.max()),active_omission_max=int(delta.sum()-delta.min()))
    return d
def adjusted(a,series,ref,panel,target):
    # Shared sign flips across intervention, policy and support choices.
    labels,j=np.unique(a.component[a.pos],return_inverse=True);j=j.ravel()
    keys=list(series)
    rows=[]
    for k,x in series.items():
        b=ref if target=='independent' else ref[k[1]]
        rows.append(np.bincount(j,weights=(x.ap-b.ap)[a.pos],minlength=len(labels)))
    m=np.stack(rows,axis=1)
    z=m/np.sqrt((m*m).sum(0,keepdims=True)).clip(1.e-10)
    observed=np.abs(z.sum(0))
    rng=np.random.default_rng(401572)
    s=np.concatenate([np.abs((rng.integers(0,2,(512,len(labels)),dtype='i1')*2.-1)@z) for i in range(16)])
    maxima=s.max(1)
    for i,(method,policy,route) in enumerate(keys):
        yield dict(panel=panel,reference=target,method=method,policy=policy,route=route,n=len(labels),family=len(keys),
          tests=np.unique(m,axis=1).shape[1],effect=m[:,i].sum()/len(j),
          marginal=(1+(s[:,i]>=observed[i]-1.e-9).sum())/8193.,familywise=(1+(maxima>=observed[i]-1.e-9).sum())/8193.)
def primary(m):
    return m in ['fixed_diverse','thin_diverse','digest_32749','thin_center','fixed_center','thin_near']
def main():
    r=data();outputs,graph=load_orders(r)
    rows=[];pairs=[];contrasts=[];status=[];joined=[];receptors=[];omissions=[];testing=[]
    for name in ['offaxis','supported_late']:
        a=cohort(r,name)
        signed=calc(a,r.stable['reference'])
        support=r.known[r.stable['reference'][a.loc,0]]
        full={k:calc(a,r.stable[k]) for k in ['consensus','tail']}
        candidates={k:calc(a,x) for k,x in outputs.items()}
        testing.extend(adjusted(a,candidates,signed,name,'independent'))
        testing.extend(adjusted(a,candidates,full,name,'released'))
        arows=np.isin(a.loc,r.rep)
        for (method,policy,scope),m in candidates.items():
            key=dict(panel=name,method=method,policy=policy,scope=scope)
            d=comparison(a,m,signed)
            rows.append({**key,**d})
            for sub,z in [('supported_head',support),('unfamiliar_head',~support),('unique',arows)]:
                status.append({**key,'subset':sub,**brief(a,m,signed,z)})
            compares={'released':full[policy]}
            if method.endswith('diverse'):
                for other in ['near','center','redundant']:
                    label=method.split('_')[0]+'_'+other
                    compares[label]=candidates[label,policy,scope]
            if scope=='routed':compares['raw']=candidates[method,policy,'raw']
            for what,b in compares.items():
                contrasts.append({**key,'against':what,**comparison(a,m,b)})
            for kind in ['opposed','responses']:
                stats,cells=compare(a,m,signed,kind,False);pairs.append({**key,'kind':kind,**stats})
            if scope=='routed':
                for un in [a.component,a.paper]:
                    select='component' if un is a.component else 'paper'
                    j=un[a.local_q];keys,ix=np.unique(un,return_inverse=True);ix=ix.ravel()
                    dmap=np.bincount(ix,weights=m.ap-signed.ap);counts=np.bincount(ix,weights=a.pos)
                    dactive=np.bincount(ix,weights=m.active-signed.active)
                    for group,k in [('leading_map',dmap.argmax()),('leading_count',dactive.argmax()),('worst_map',dmap.argmin())]:
                        mask=un==keys[k];use=mask[a.local_q[a.j]]
                        omissions.append({**key,'group':select,'which':group,'documents':'|'.join(sorted(set(a.doc[use]))),
                           'delta_a':int(dactive[k]),'influence':dmap[k]/a.pos.sum(),'omit_active':int(dactive.sum()-dactive[k]),
                           'omit_map':(dmap.sum()-dmap[k])/(a.pos.sum()-counts[k])})
                accrual=(m.rank<=10)&(signed.rank>10)
                loss=(m.rank>10)&(signed.rank<=10)
                for y,title in [(True,'active'),(False,'weak')]:
                    act=a.y==y;plus=act&accrual;minus=act&loss
                    joined.append({**key,'sign':title,'gained':plus.sum(),'lost':minus.sum(),
                      'gained_targets':len(np.unique(a.t[plus])),'lost_targets':len(np.unique(a.t[minus])),
                      'reports_gained':len(np.unique(a.paper[a.local_q[plus]])),'reports_lost':len(np.unique(a.paper[a.local_q[minus]]))})
                for t in np.unique(a.t):
                    yes=(a.t==t)&a.y;neg=(a.t==t)&~a.y
                    if not ((m.rank!=signed.rank)&(a.t==t)).any() and not a.which:continue
                    receptors.append({**key,'target':a.acc[t],'active':yes.sum(),'weak':neg.sum(),
                       'signed_a':(yes&(signed.rank<=10)).sum(),'signed_w':(neg&(signed.rank<=10)).sum(),
                       'joint_a':(yes&(m.rank<=10)).sum(),'joint_w':(neg&(m.rank<=10)).sum(),
                       'signed_a1':(yes&(signed.rank==1)).sum(),'signed_w1':(neg&(signed.rank==1)).sum(),
                       'joint_a1':(yes&(m.rank==1)).sum(),'joint_w1':(neg&(m.rank==1)).sum()})
    out=dict(policy=rows,paired=contrasts,preferences=pairs,strata=status,proteins=receptors,admissions=joined,omissions=omissions,graph=graph,adjustment=testing)
    folder=BASE/'assessment'
    for k,v in out.items():table(folder/(k+'.tsv'),v)
    write(folder/'results.json',dict(forecasts=sha(BASE/'forecasts.json'),code=sha(Path(__file__)),measure=sha(HERE/'measure.py'),
        original=sha(T/'assessment/analysis.json'),results={k:sha(folder/(k+'.tsv')) for k in out}))
    for x in rows:
        if x['scope']=='routed':
            print(x['panel'],x['method'],x['policy'],round(x['map10'],5),x['delta_a'],x['delta_w'],x['delta_a1'],x['delta_w1'],round(x['omitted_min'],5))
if __name__=='__main__':main()
