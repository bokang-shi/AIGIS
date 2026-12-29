"""Lock all diversity and density interventions before opening development signs."""
from comparators import *
from chemical_ballot import SALTS,select,diversity,counts,split_keys,route
FOLDER=T/'diversity'
DENSITY=['fixed','thin']
SETTINGS=['digest_'+str(i) for i in SALTS]+[d+'_'+k for d in DENSITY for k in ['near','center','diverse','redundant']]
def descriptor(r,p,e):
    k=p>=0
    j=p.clip(min=0)
    fp=r.fp[:,0];pop=counts(fp)
    redundancy=np.zeros_like(p,dtype='f')
    for t in range(1,12):
        q=np.flatnonzero(k[:,t])
        if len(q):
            assert (p[q,:t]>=0).all()
            redundancy[q,t]=diversity(fp,pop,p[q,t],p[q,:t])
    m=k.copy();m[:,0]=False
    parent=r.known[r.stable['reference'][:,0]]
    out={}
    for name,s in [('library',np.ones(N,bool)),('supported_head',parent),('unfamiliar_head',~parent)]:
        a=s[:,None]&k;b=s[:,None]&m
        out[name]=dict(n=s.sum(),edges=a.sum(),mean_degree=k[s].sum(1).mean(),two=(k[s].sum(1)>=2).sum(),twelve=(k[s].sum(1)==12).sum(),
            following_sim=redundancy[b].mean(),radius=e[:,:,0][a].mean(),blend=e[:,:,1][a].mean(),cross_paper=(a&(r.paper[j]!=r.paper[:,None])).sum(),
            same_scaffold=(a&(r.scaffold[j]==r.scaffold[:,None])).sum())
    return out
def compact(r,label,y,p,e,detail,extra):
    policy={};summary={};base=r.stable['reference']
    for k in ['consensus','tail']:
        z=getattr(y,k)
        i=np.flatnonzero((base!=z).any(1))
        policy[k+'_row']=i.astype('i2')
        policy[k]=z[i].astype('i2')
        choice=route(base,r.stable[k],z,r.known)
        assert np.array_equal(z[~r.ok],base[~r.ok])
        if k=='tail':assert np.array_equal(choice[:,:5],base[:,:5]) and np.array_equal(z[:,:5],base[:,:5])
        summary[k]=dict(changed=len(i),raw=dig(z),routed=dig(choice))
    f=FOLDER/(label+'.npz')
    if f.exists():
        for k,v in arrays(f).items():assert np.array_equal(v,policy[k])
    else:np.savez_compressed(f,**policy)
    write(f.with_suffix('.json'),dict(arm=label,code=sha(Path(__file__)),api=sha(HERE/'chemical_ballot.py'),
          geometry=sha(FOLDER/'geometry.json'),source=sha(HERE/'comparators.py'),weights=sha(T/'replay.json'),data=sha(f),
          summary=summary,diagnostics=detail,caliper=extra,peers=dig(p),edge=dig(e)))
    notice(label,int(detail['library']['edges']),float(detail['library']['following_sim']),f.stat().st_size)
def constrained(p,e,center):
    v=p>=0
    ref,alt=center
    assert np.array_equal(v,ref>=0)
    diff=np.abs(e[v]-alt[v])
    combined=np.abs((e[v]-alt[v])@np.array([.42,.58],'f'))
    assert diff[:,0].max()<.020002 and combined.max()<.020002
    return dict(different=int((p!=ref).sum()),radius_gap_max=diff[:,0].max(),combined_gap_max=combined.max(),mean_abs_gap=diff[:,0].mean())
def main():
    r=load_models(data())
    info=note(FOLDER/'geometry.json')
    assert info['parent']==sha(T/'graphs.json') and info['plan']==sha(HERE/'DIVERSITY_PLAN.md')
    assert info['code']==sha(HERE/'diversity_geometry.py')
    packets=arrays(pin(FOLDER/'geometry.npz',info['sha']))
    for k,p in packets.items():assert dig(p)==info['actual'][k]
    wide=packets['wide']
    baseline=r.stable['peer'];be=edges(r,baseline)
    assert np.array_equal(np.where(be[:,:,0]>.33,baseline,-1),wide[:,:12])
    notice('loaded')
    wide_edges=edges(r,wide)
    assert np.array_equal(wide_edges[:,:,0]>.33,wide>=0)
    controls={};geometry={}
    for name in SETTINGS:
        if name.startswith('digest'):
            salt=int(name.split('_')[1]);b=split_keys(r.fp[r.rep],salt)[r.group]
            raw=packets[name];valid=raw>=0
            assert ((b[raw]==b[:,None])|~valid).all()
            # Empty slots can be removed without changing any vote or aggregate.
            order=np.argsort(~valid,axis=1,kind='stable')
            p=np.take_along_axis(raw,order,axis=1).astype('i4');e=edges(r,p)
        else:p,e=select(r.fp,wide,wide_edges,name)
        assert ((r.group[p]!=r.group[:,None])|(p<0)).all()
        if name.endswith('_center'):controls[name.split('_')[0]]=(p,e)
        detail=descriptor(r,p,e)
        n=(p>=0).sum(1)
        extra={}
        if name.endswith(('_diverse','_redundant')):extra=constrained(p,e,controls[name.split('_')[0]])
        if not name.startswith('digest'):
            density=name.split('_')[0]
            if density in geometry:assert np.array_equal(n,geometry[density])
            else:geometry[density]=n
        f=FOLDER/(name+'.json')
        if f.exists():
            m=note(f);assert m['api']==sha(HERE/'chemical_ballot.py') and m['peers']==dig(p)
            assert m['code']==sha(Path(__file__)) and m['data']==sha(f.with_suffix('.npz'))
            continue
        y=decisions(r,p,e)
        if name=='fixed_near':
            for key in ['consensus','tail']:
                assert np.array_equal(getattr(y,key),r.stable[key])
        compact(r,name,y,p,e,detail,extra)
    write(FOLDER/'forecasts.json',dict(sources={k:sha(HERE/k) for k in ('comparators.py','graphs.py','simulate.py','diversity_geometry.py','diversity_score.py','material.py','chemical_ballot.py')},
            data=sha(FOLDER/'geometry.json'),methods={k:sha(FOLDER/(k+'.json')) for k in SETTINGS},
            base=sha(T/'replay.json'),plan=sha(HERE/'DIVERSITY_PLAN.md')))
    notice('forecasts',sha(FOLDER/'forecasts.json'))
if __name__=='__main__':main()
