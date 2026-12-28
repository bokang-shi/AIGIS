"""Retrospective clustered attribution of two already issued molecular experiments."""
from pathlib import Path
import os,sys,csv,json,ctypes,hashlib,subprocess,tempfile
import numpy as np
from scipy.stats import t as student

HERE=Path(__file__).resolve().parent
HOME=Path(os.environ['XX'])
ARCHIVE=HOME/'results/native'
INVENTORY='49416b2769f896ff940b1721ef792c00fe795a95ced86fa5277cfc2cfc4fe76f'
HISTORIES={'late':'7ecaa5ba131c9701b6067ae297c62b9d1ce6720f874f6000047421f12c1f3b18',
           'early':'e9792b6a0bf496880d3b60713ca945acb5bd00f3b95ca232be33d728770dd840'}
FP=['43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c',
    '8f5d06ca013af21d19dd449e20e0b6312dc8865469db5af20c92e1a8008a0924']
EARLY='nEarlyIssue/59ef4ffae8032a35/345650.pbs-8'
EARLY_DIGEST='48c10d95e5479cd449c9ddcd20ab13b50562cfd1557ca7cdc543624a19300529'
PROOF='b32de55e807b00669c1bffd6f344e847ff738b653cb72e8d757f0bb5d21e2a5f'
OUT=HOME/'results/biology/support_a'/os.environ['PBS_JOBID']
METHODS=('protein','direct','scrambled')
COUNTS=np.array([i.bit_count()for i in range(256)],'u1')

def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h):
    if sha(p)!=h:raise ValueError(p.name)
    return p

def reopen():
    root=HOME/'releases'/INVENTORY[:16]
    for row in verify(root/'SHA256SUMS',INVENTORY).read_text().splitlines():
        h,name=row.split('  ',1);p=(root/name).resolve()
        assert p.is_relative_to(root.resolve())
        verify(p,h)
    sys.path.insert(0,str(root/'native'))
    import early_results20 as e
    ref=json.loads(verify(ARCHIVE/'nEarlyRead'/INVENTORY[:16]/'345684.pbs-8/summary.json',PROOF).read_text())
    assert ref['early']==EARLY_DIGEST and ref['late']==e.LATE_DIGEST and sha(e.__file__)==ref['script']
    axis,q,k,early=e.roster(ARCHIVE,EARLY,EARLY_DIGEST)
    data,scorer,base,late,_,_=e.previous.forecasts(HOME,e.LATE,e.LATE_DIGEST)
    np.testing.assert_array_equal(q,data['q'][18323:])
    np.testing.assert_array_equal(k,data['fold'][18323:])
    assert len(data['q'])==21841 and (data['n']>0).sum()==18149
    orders={s:np.concatenate((late[s],early[s]))for s in METHODS}
    ranks={};ap={};totals={}
    for name,order in orders.items():
        y=data['y'][np.arange(len(order))[:,None],order]
        act=y==1
        ap[name]=(act*act.cumsum(1)/np.arange(1,11))/np.maximum(data['n'][:,None],1)
        totals[name]=float(ap[name].sum()/18149)
        ranks[name]=np.zeros_like(data['y'])
        ranks[name][np.arange(len(order))[:,None],order]=np.arange(1,11)
    np.testing.assert_allclose(list(totals.values()),[.652460,.642543,.641742],atol=6e-7,rtol=0)
    print('REOPENED',totals,flush=True)
    data.update(axis=axis)
    return data,ranks,ap,totals

def load_history(clock,rows,d):
    path=Path(os.environ['XIX'])/'inputs/independent/profiles'/(clock+'_inputs.npz')
    with np.load(verify(path,HISTORIES[clock]),allow_pickle=False)as z:
        address,ptr,t,r=[z[key]for key in ('address','ptr','target','roles')]
        np.testing.assert_array_equal(z['eligible'],d['axis'])
        keys=z['q']
        pos=np.searchsorted(keys,d['q'][rows])
        np.testing.assert_array_equal(keys[pos],d['q'][rows])
        f=np.ascontiguousarray(z['fp'][pos,0])
    assert len(address)=={'late':953394,'early':794027}[clock]
    assert t.min()>=0 and t.max()<2117 and len(t)==len(r)==ptr[-1]
    # Same unconflicted positive rule as the historical sign projection.
    ok=(((r&5)!=0)&((r&10)==0))|(((r&15)==0)&((r&96)==32))
    owner=np.repeat(address,np.diff(ptr))[ok]
    targets=d['axis'][t[ok]]
    assert np.all((owner>=0)&(owner<1401655))
    owner=owner[np.argsort(targets,kind='stable')].astype('i4')
    counts=np.bincount(targets,minlength=d['y'].shape[1]).astype('i4')
    start=np.r_[0,counts.cumsum()].astype('i4')
    return f,owner,counts,start

def kernel():
    with tempfile.TemporaryDirectory()as tmp:
        f=Path(tmp)/'closest.so'
        subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-march=native','-fPIC','-shared',
                        str(HERE/'closest20.cpp'),'-o',str(f)],check=True)
        func=ctypes.CDLL(str(f)).closest
        func.restype=None
        func.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*9
        return func

def identify(d):
    training=Path(os.environ['WORK'])/'phase17/input'
    x=np.empty((1401655,256),'u1')
    for j,(file,sl) in enumerate([('measured.npy',slice(658360)),('broad.npy',slice(658360,None))]):
        x[sl]=np.load(verify(training/file,FP[j]),mmap_mode='r')[:,0]
    norms=COUNTS[x].sum(1,dtype='i4')
    closest=kernel();pairs=[];total=0
    for clock,rows in [('late',np.arange(18323)),('early',np.arange(18323,21841))]:
        q,order,c,start=load_history(clock,rows,d)
        u,v=np.nonzero(d['y'][rows])
        u=u.astype('i4');v=v.astype('i4')
        hit=np.zeros((len(u),2),'i4');qn=COUNTS[q].sum(1,dtype='i4')
        assert q.shape==(len(rows),256) and q.dtype==np.uint8
        values=[q,x,qn,norms,u,v,start,order,hit]
        assert all(z.flags.c_contiguous for z in values)
        closest(len(u),*[int(z.ctypes.data)for z in values])
        assert np.all(hit[:,0]>=0) and np.all(hit[:,1]>0)and np.all(hit[:,0]<=hit[:,1])
        checks=0
        for i in np.linspace(0,len(u)-1,80,dtype=int):
            ix=order[start[v[i]]:start[v[i]+1]]
            a=COUNTS[x[ix]&q[u[i]]].sum(1)
            b=COUNTS[x[ix]|q[u[i]]].sum(1)
            assert abs((a/b.clip(1)).max(initial=0)-hit[i,0]/hit[i,1])<1.e-10
            checks+=1
        print('DISTANCE',clock,len(u),int(c[v].sum()),checks,flush=True)
        total+=checks
        pairs.append(np.column_stack([rows[u],v,c[v],hit]))
    items=np.vstack(pairs)
    np.testing.assert_array_equal(items[:,:2],np.transpose(np.nonzero(d['y'])))
    return items,total

def ci(value,keys):
    count=len(value);_,k=np.unique(keys,return_inverse=True)
    k=k.ravel()
    a=np.bincount(k,weights=value);n=np.bincount(k)
    g=len(a)
    if g<2:return g,'','','',''
    z=value.mean()
    se=np.sqrt((g/(g-1))*np.square(a-z*n).sum())/count
    h=student.ppf(.975,g-1)*se
    drop=(a.sum()-a)/(count-n)
    return g,z-h,z+h,drop.min(),drop.max()

def analyse(d,ranks,ap,z,totals):
    u,v,n,a,b=z.T
    positive=d['y'][u,v]>0
    eligible=np.isin(v,d['axis'])
    assert (n[~eligible]==0).all()
    support=np.select([~eligible,n==0,n<20,n<100,n<500],['outside','0','1-19','20-99','100-499'],'500+')
    novelty=np.select([~eligible,n==0,a*10<b*3,a*2<b,a*10<b*7],
                      ['outside','none','<0.30','0.30-0.50','0.50-0.70'],'>=0.70')
    setsize=np.where(d['n'][u]==1,'one',np.where(d['n'][u]>1,'multiple','zero'))
    measures={};tables=[];single=[]
    for name in METHODS:
        place=ranks[name][u,v]
        credit=ap[name][u,np.maximum(place.astype(int)-1,0)]*(place>0)
        assert np.all(credit[~positive]==0) and abs(credit.sum()/18149-totals[name])<1.e-12
        measures[name]=np.column_stack([place==1,place>0,credit])
    for clock,pick in [('pooled',np.ones(len(u),bool)),('late',u<18323),('early',u>=18323)]:
        denom=np.count_nonzero((d['n']>0)&(np.arange(len(d['n']))<18323 if clock=='late'else
                                            np.arange(len(d['n']))>=18323 if clock=='early'else True))
        for category,values in [('all',np.full(len(n),'all')),('support',support),('similarity',novelty),('actives',setsize)]:
            for key in sorted(np.unique(values[pick])):
                ix=pick&(values==key)
                for sign,mask in [('active',positive),('weak',~positive)]:
                    use=ix&mask
                    if not use.any():continue
                    for op in ('direct','scrambled'):
                        for j,metric in enumerate(('first','ten','ap')):
                            if j==2 and sign=='weak':continue
                            lhs=measures['protein'][use,j];rhs=measures[op][use,j];diff=lhs-rhs
                            g,lo,hi,dmin,dmax=ci(diff,d['g'][u[use]])
                            k,tl,th,tmin,tmax=ci(diff,v[use])
                            tables.append(dict(clock=clock,category=category,stratum=key,sign=sign,metric=metric,
                                    comparator=op,records=len(lhs),queries=len(np.unique(u[use])),groups=g,targets=k,
                                    aligned=lhs.sum(),reference=rhs.sum(),net=diff.sum(),
                                    improved=(diff>0).sum(),decreased=(diff<0).sum(),
                                    aligned_rate=lhs.mean(),reference_rate=rhs.mean(),delta=diff.mean(),
                                    study_low=lo,study_high=hi,protein_low=tl,protein_high=th,
                                    drop_one_study_min=dmin,drop_one_study_max=dmax,
                                    drop_one_protein_min=tmin,drop_one_protein_max=tmax,
                                    map_contribution=diff.sum()/denom if j==2 else ''))
                use=ix&positive&(setsize=='one')
                if not use.any():continue
                assert len(set(u[use]))==use.sum()
                for op in ('direct','scrambled'):
                    for j,metric in enumerate(('hit1','hit10','map10')):
                        lhs=measures['protein'][use,j];rhs=measures[op][use,j];diff=lhs-rhs
                        g,lo,hi,_,_=ci(diff,d['g'][u[use]])
                        k,tl,th,lower,upper=ci(diff,v[use])
                        single.append(dict(clock=clock,category=category,stratum=key,metric=metric,
                            comparator=op,queries=len(lhs),groups=g,targets=k,aligned=lhs.mean(),
                            reference=rhs.mean(),delta=diff.mean(),study_low=lo,study_high=hi,
                            protein_low=tl,protein_high=th,drop_one_protein_min=lower,drop_one_protein_max=upper))
    for k in ('direct','scrambled'):
        for var in ('all','similarity','actives','support'):
            val=sum(t['map_contribution']for t in tables if t['clock']=='pooled' and t['category']==var
                    and t['metric']=='ap'and t['comparator']==k)
            assert abs(totals['protein']-totals[k]-val)<1.e-12
    return tables,single

def main():
    assert __debug__
    d,ranks,ap,totals=reopen()
    pairs,m=identify(d)
    records,one=analyse(d,ranks,ap,pairs,totals)
    OUT.mkdir(exist_ok=False,parents=True)
    for name,rows in [('records',records),('single',one)]:
        with (OUT/(name+'.tsv')).open('x',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
            w.writeheader();w.writerows(rows)
    (OUT/'audit.json').write_text(json.dumps(dict(source=INVENTORY,results=PROOF,
           queries=len(d['q']),records=len(pairs),scores=totals,comparisons=len(records),
           distances_checked=m,exact_additive_map=True,training=False,
           scripts={name:sha(HERE/name)for name in ['SUPPORT.md','attribution20.py','closest20.cpp']},
           profiles=HISTORIES,chemistry=FP),indent=2,sort_keys=True)+'\n')
    (OUT/'signed.json').write_text(json.dumps({p.name:sha(p)for p in OUT.iterdir()},sort_keys=True))
    print('VERIFIED',sha(OUT/'signed.json'),flush=True)

if __name__=='__main__':main()
