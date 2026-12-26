"""Independent adjudication of locked development decisions. All unobserved pairs remain unlabelled."""
from material import *
from itertools import groupby
import io
def table(f,rows):
    rows=list(rows);assert rows
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(rows)
    f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists():assert f.read_bytes()==out.getvalue().encode('utf8')
    else:f.write_bytes(out.getvalue().encode('utf8'))
def readtable(f):return list(csv.DictReader(f.read_text('utf8').splitlines(),delimiter='\t'))
def pct(x):return float(x.mean()) if len(x) else None
def groups(keys,pair,truth):
    """Index every opposite-sign contrast once per comparison cell."""
    v=np.unique(np.column_stack([*keys,pair]),axis=0)
    p=v[:,-1];begin=np.r_[0,np.flatnonzero((v[1:,:-1]!=v[:-1,:-1]).any(1))+1]
    n=np.diff(np.r_[begin,len(v)])
    act=np.add.reduceat(truth[p].astype('i8'),begin)
    hot=np.flatnonzero((act>0)&(act<n))
    cells=[];aa=[];ww=[];indices=[]
    for i in hot:
        j=p[begin[i]:begin[i]+n[i]];a=j[truth[j]];w=j[~truth[j]]
        aa.append(np.repeat(a,len(w)));ww.append(np.tile(w,len(a)))
        indices.append(np.full(len(a)*len(w),len(cells),'i4'));cells.append(v[begin[i],:-1])
    l=lambda u:np.concatenate(u) if u else np.array([],dtype='i4')
    return NS(a=l(aa),w=l(ww),item=l(indices),keys=np.array(cells,dtype='i4').reshape(-1,len(keys)),total=len(cells))
def cohort(r,name):
    assert note(T/'orders/full.json')['summary']['tail']['same_as_release']
    a=registration(r,name)
    tl=arrays(A/'registry/forward_union/chronology.npz','offaxis_paper','supported_late_paper')
    assert not np.intersect1d(a.doc,np.concatenate(list(tl.values()))).size
    a.name=name;a.n=len(a.loc);a.which=name=='offaxis'
    a.paper=r.paper[a.loc];a.component=r.component[a.loc];a.identity=r.group[a.loc]
    a.local_q=np.searchsorted(a.loc,a.q)
    assert np.array_equal(a.loc[a.local_q],a.q)
    use='report_endpoint' if a.which else 'report_ep'
    with np.load(a.path,allow_pickle=False) as f:
        a.t=f['t'][a.pairs].astype('i4')
        a.ep=f[use][a.record].astype('U')
        assert not np.any(r.known[a.t]==a.which)
        assert len(np.unique(a.q.astype('i8')*20429+a.t))==len(a.q)
        # Access the previously released target signs only at approved addresses.
        y=f['y'][a.pairs];assert np.isin(y,[0,1]).all();a.y=y==1
    a.count=np.bincount(a.local_q[a.y],minlength=a.n)
    a.pos=a.count>0
    a.acc=arrays(A/'registry/full/axis.npz','acc')['acc']
    a.docs,idoc=np.unique(a.doc,return_inverse=True)
    a.eps,iep=np.unique(a.ep,return_inverse=True)
    d=idoc.ravel();e=iep.ravel();idx=a.local_q[a.j]
    a.doc_map=np.unique(np.column_stack((idx,d)),axis=0)
    a.multi=np.bincount(a.doc_map[:,0],minlength=a.n)>1
    # Each registered q,t pair is unambiguous across all its records by construction.
    a.opposed=groups((idx,d,e),a.j,a.y)
    a.responses=groups((a.t[a.j],d,e),a.j,a.y)
    keys=np.column_stack((a.local_q,a.t,a.y))
    a.digest=dig(keys)
    assert (a.n,a.pos.sum(),a.y.sum())==((471,282,282) if a.which else (21470,17884,19266))
    return a
def calc(a,o):
    x=o[a.loc]
    assert x.shape==(a.n,10) and np.all(np.diff(np.sort(x,axis=1),axis=1)>0)
    ranks=np.where(x[a.local_q]==a.t[:,None],np.arange(1,11),11).min(1)
    y=np.zeros((a.n,11),'i1');ok=ranks<=10
    y[a.local_q[ok],ranks[ok]-1]=np.where(a.y[ok],1,-1)
    y=y[:,:10];act=y==1;weak=y==-1
    credit=(act.cumsum(1)*act/np.arange(1,11)).sum(1)/a.count.clip(min=1)
    assert act.sum()==(ok&a.y).sum() and weak.sum()==(ok&~a.y).sum()
    return NS(x=x,rank=ranks,sign=y[:,0],ap=credit,active=act.sum(1),weak=weak.sum(1),a1=act[:,0].astype('i4'),
              w1=weak[:,0].astype('i4'),hit=act.any(1).astype('i4'),recall=act.sum(1)/a.count.clip(min=1))
def brief(a,m,b,scope=None):
    s=np.ones(a.n,bool) if scope is None else scope
    j=s&a.pos;i=s[a.local_q];yes=i&a.y;neg=i&~a.y
    rise=(m.rank<=10)&(b.rank>10);loss=(b.rank<=10)&(m.rank>10)
    return dict(n=s.sum(),positive=j.sum(),changed=((m.x!=b.x).any(1)&s).sum(),first_changed=((m.x[:,0]!=b.x[:,0])&s).sum(),
      membership=((np.sort(m.x,axis=1)!=np.sort(b.x,axis=1)).any(1)&s).sum(),
      map10=pct(m.ap[j]),delta_map10=pct((m.ap-b.ap)[j]),hit1=pct(m.a1[j]),hit10=pct(m.hit[j]),recall10=pct(m.recall[j]),
      active=m.active[s].sum(),weak=m.weak[s].sum(),active1=m.a1[s].sum(),weak1=m.w1[s].sum(),
      plus_a=(yes&rise).sum(),lost_a=(yes&loss).sum(),plus_w=(neg&rise).sum(),lost_w=(neg&loss).sum(),
      delta_a=(m.active-b.active)[s].sum(),delta_w=(m.weak-b.weak)[s].sum(),
      delta_a1=(m.a1-b.a1)[s].sum(),delta_w1=(m.w1-b.w1)[s].sum(),new_proteins=len(set(a.t[yes&(m.rank<=10)])-set(a.t[yes&(b.rank<=10)])),
      hit_proteins=np.unique(a.t[yes&(m.rank<=10)]).size,
      weak_to_active=((b.sign<0)&(m.sign>0)&s).sum(),active_to_weak=((b.sign>0)&(m.sign<0)&s).sum(),
      weak_to_unobserved=((b.sign<0)&(m.sign==0)&s).sum(),active_to_unobserved=((b.sign>0)&(m.sign==0)&s).sum(),
      unobserved_to_weak=((b.sign==0)&(m.sign<0)&s).sum(),unobserved_to_active=((b.sign==0)&(m.sign>0)&s).sum())
def effect(x,group,scale=1):
    if not len(x):return {}
    g,k,n=np.unique(group,return_inverse=True,return_counts=True)
    d=np.bincount(k.ravel(),weights=x)
    assert np.isclose(d.sum(),np.sum(x))
    rng=np.random.default_rng(167191)
    samples=[]
    for _ in range(16):
        ix=rng.integers(0,len(n),(256,len(n)))
        samples.append(d[ix].sum(1)/n[ix].sum(1)*scale)
    lo,hi=np.quantile(np.concatenate(samples),[.025,.975])
    loo=(d.sum()-d)/(len(x)-n).clip(min=1)*scale
    return dict(units=len(n),total=len(x),effect=float(x.mean())*scale,lo=lo,hi=hi,unit_average=(d/n).mean(),
       improved=(d>1.e-10).sum(),worse=(d< -1.e-10).sum(),omitted_min=loo.min() if len(n)>1 else None,omitted_max=loo.max() if len(n)>1 else None)
def pref(r,cell):
    left=r[cell.a];right=r[cell.w]
    return ((left<right)+.5*(left==right)),(left<=10)&(right<=10)
def compare(a,m,b,kind='opposed',include_groups=False):
    cell=getattr(a,kind);keys=cell.keys
    if not len(keys):return dict(comparisons=0,groups=0),[]
    left,seen=pref(m.rank,cell);old,seen0=pref(b.rank,cell);both=seen&seen0
    assert (left[both]!=.5).all() if kind=='opposed' else True
    v=np.bincount(cell.item,weights=left)/np.bincount(cell.item)
    u=np.bincount(cell.item,weights=old)/np.bincount(cell.item)
    block=a.component[a.local_q[cell.a]]
    assert np.array_equal(block,a.component[a.local_q[cell.w]])
    summary=dict(comparisons=len(left),groups=cell.total,studies=np.unique(keys[:,1]).size,
       participants=np.unique(keys[:,0]).size,old_equal=u.mean(),equal=v.mean(),old_pooled=old.mean(),pooled=left.mean(),
       gain=(left>old).sum(),loss=(left<old).sum(),flips_to_active=((left==1)&(old==0)).sum(),flips_to_weak=((left==0)&(old==1)).sum(),
       common_both=len(left[both]),old_in_common=pct(old[both]),new_in_common=pct(left[both]),
       **effect(left-old,block))
    records=[]
    if include_groups and kind=='responses':
        for i,k in enumerate(keys):
            t,doc,ep=k
            h=cell.item==i
            records.append(dict(accession=a.acc[t],document=a.docs[doc],endpoint=a.eps[ep],comparisons=h.sum(),
             positive=np.unique(cell.a[h]).size,weak=np.unique(cell.w[h]).size,before=u[i],after=v[i],difference=v[i]-u[i]))
    return summary,records
def orders(r,key):
    if key=='original':
        f=arrays(D/'decisions.npz','row','reference','reference__tail','reference__consensus')
        assert np.array_equal(f['row'],r.row) and np.array_equal(f['reference'],r.stable['reference'])
        return {k:f['reference__'+k] for k in ('tail','consensus')}
    if key=='independent':return dict(reference=r.stable['reference'])
    idx=note(T/'orders'/(key+'.json'))
    assert idx['geometry']==sha(T/'graphs.json')
    v=arrays(pin(T/'orders'/(key+'.npz'),idx['file']))
    x={}
    for k in ['consensus','tail']:
        a=r.stable['reference'].copy();a[v[k+'_row']]=v[k]
        assert dig(a)==idx['summary'][k]['sha']
        if key=='full':assert np.array_equal(a,r.stable[k])
        x[k]=a
    return x
def check(a,m,b,kind,key):
    row=next(k for k in readtable(C/'validation/metrics.tsv') if k['panel']==a.name and k['policy']==kind)
    for field in ['map10','hit1','recall10','hit10','active','weak','active1','weak1']:
        previous='old_' if key=='original' else ''
        assert np.isclose(brief(a,m,b)[field],float(row[previous+field]),atol=1.e-12,rtol=0.),field
def short():
    r=data()
    for name in ['offaxis','supported_late']:
        a=cohort(r,name);b=calc(a,r.stable['reference'])
        print(name,a.opposed.total,a.responses.total,a.multi.sum(),len(a.docs),np.unique(a.component).size,flush=True)
        for run in ['original','full','paper','other_paper','other_component','no_scaffold','eligible_first']:
            if not (run=='original' or (T/'orders'/(run+'.json')).exists()):continue
            for k,o in orders(r,run).items():
                m=calc(a,o);v=brief(a,m,b)
                if run in ('original','full'):check(a,m,b,k,run)
                print(run,k,round(v['map10'],6),v['delta_a'],v['delta_w'],v['delta_a1'],v['delta_w1'],
                      'W>A',v['weak_to_active'],'A>W',v['active_to_weak'])
                if run=='full':
                    for what in ('opposed','responses'):print(what,compare(a,m,b,what)[0])
if __name__=='__main__':short()
