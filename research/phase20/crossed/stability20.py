"""Fresh centre draws, blocked historical subsamples and additional annotation controls."""
from base20 import *
import shape20 as s
import gallery20 as gallery
from dependence20 import project
import multiprocessing as mp

PROFILE='2cfd5f86404d96b8047fac27882baae2537224d554c9ed730217bdd94af0e602'
ROOT20=Path(os.environ['XX'])
TAG=s.TAG
CASES=[('full',47317),('full',61987),('full',73471),('full',92189),
       ('no_drugs',50891),('no_receptors',83813),('reduced',45481),('reduced',93637)]
ANNOTATION=['shuffle_1','shuffle_2','residue_1','residue_2','rotate']
CODES=['stability20.py','STABILITY.md','dependence20.py','DEPENDENCE.md',*s.SOURCES]

def select(z,training,rng,kind):
    keep=np.ones(len(training),bool)
    for field,mode in [('dc','no_drugs'),('tc','no_receptors')]:
        if kind not in (mode,'reduced'):
            continue
        cluster=z[field][training]
        unq=np.unique(cluster)
        excluded=rng.permutation(unq)[:len(unq)//5]
        keep&=~np.isin(cluster,excluded)
        assert not np.intersect1d(cluster[keep],excluded).size
    assert keep.sum()>2000
    return training[keep]

def represent(b,focus,rng):
    if PLAN=='repeat':
        x,reassigned=s.receptors(b,focus,rng)
        a=s.BANK.struct
        def single(index):
            return s.normal(sum(s.profile(s.features(a[:,index,k],b,s.BANK.available),focus)
                                for k in (1,2,3)))
        raw=A['prot_local']
        scores=np.asarray(raw[:,focus],dtype='f')
        scores-=scores[b].mean(0)
        scores=s.normal(scores)
        x.update(isolated_mask=single(1),isolated_perm=single(2),alignment=scores)
        return x
    def mix(a,valid):
        return s.normal(sum(s.profile(s.features(a[:,k],b,valid),focus) for k in (1,2,3)))
    common=mix(s.BANK.t5,np.ones(len(s.BANK.struct),bool))
    r={}
    for j,key in enumerate(['combined','masked','permuted']):
        r[key]=s.normal(common+mix(s.BANK.struct[:,j],s.BANK.available))
    for j,key in enumerate(ANNOTATION):
        r[key]=s.normal(common+mix(NEW[:,j],s.BANK.available))
    return r

def solve(z,i,j,rng):
    centres=rng.choice(i,s.CENTRES,replace=False)
    d=z['drug'];t=z['t']
    a=np.unique(d[i]);b=np.unique(t[i])
    tp,tp_map=np.unique(t[j],return_inverse=True)
    mol,_=s.chemicals(a,d[centres],rng)
    receptor=represent(b,t[centres],rng)
    terms={};models=dict(landmarks=centres,bank=i)
    y=z['y'][i].astype('d')
    cm=s.differences(d[i]);cp=s.differences(t[i])
    err=0.
    x=mol['shape']
    grid=np.r_[i,j]
    for key,u in receptor.items():
        h=s.design(x[d[grid]],u[t[grid]])
        score,w,mu,e=s.estimate(h,y,cm,cp)
        err=max(e,err)
        used=project(x[a],u[tp],w,mu,True)[tp_map.ravel()]
        assert np.isfinite(used).all() and np.isfinite(score).all()
        np.testing.assert_allclose((s.design(x[d[j[:2]]],u[t[j[:2]]])-mu)@w,score[:2],atol=3e-6)
        terms[key]=np.column_stack([used,score[:,1]])
        models[key+'_beta']=w
        models[key+'_centre']=mu
    return terms,models,err

def worker(job):
    sd,c=job;z,_=DATA[sd]
    train,j=cut(z['fold'],c)
    disjoint(z,train,j)
    name=f'{sd}_{c:02d}'
    tick=time.monotonic()
    batch=RUNNER/'blocks'/(name+'.npz')
    target=WEIGHTS/(name+'.npz');book=batch.with_suffix('.json')
    spec=dict(sd=sd,c=c,program=CODE,controls=CHECK,task=PLAN,earlier=PROFILE,
              train=digest(train),test=digest(j),cases=[list(t)for t in TASKS])
    if book.is_file():
        r=get(book)
        assert r['spec']==spec
        gallery.verified(batch,r['forecast']);gallery.verified(target,r['model'])
        return r
    params={};result={};fitted=[]
    for k,(setting,u)in enumerate(TASKS):
        rng=np.random.default_rng(u+sd*409+c*337)
        i=select(z,train,rng,setting)
        disjoint(z,i,j)
        terms,v,err=solve(z,i,j,rng)
        for field,f in terms.items():
            result[f'{k}_{field}']=f
        for key,g in v.items():
            params[f'{k}_{key}']=g
        fitted.append(dict(arm=setting,n=len(i),seed=u,digest=digest(i),fits=3*len(terms),error=err))
    save(batch,held=j,**result)
    save(target,**params)
    r=dict(key=name,model=sha(target),forecast=sha(batch),spec=spec,fitted=fitted,seconds=time.monotonic()-tick)
    write(book,r)
    log('DONE',name,len(result)*3,round(r['seconds'],2))
    return r

def describe(older,cols):
    methods=older.copy()
    base=older['wide']
    def weighted(key,ids=None,axis=1):
        if ids is None:ids=range(4)
        return np.mean([cols[f'{i}_{key}'][:,axis]for i in ids],axis=0)
    mask=weighted('masked')
    perm=weighted('permuted')
    intact=weighted('combined')
    live=mask-perm
    methods.update(replicated=base+.50*live,ordered=base+.50*(intact-perm),
                   exposed=base+.50*(intact-mask),with_mask=base+.50*mask,
                   with_structure=base+.50*intact,no_shifts=base+.50*perm)
    for k in range(len(TASKS)):
        methods[f'draw_{k}']=base+.5*(weighted('masked',[k])-weighted('permuted',[k]))
    for k,h in enumerate(['standard','mix','conditional','paired']):
        methods[h+'_alternate']=base+.5*(weighted('masked',axis=k)-weighted('permuted',axis=k))
    if PLAN=='repeat':
        methods.update(thinned=base+.50*(weighted('masked',range(4,8))-weighted('permuted',range(4,8))),
                       double_reduction=base+.5*(weighted('masked',[6,7])-weighted('permuted',[6,7])),
                       moved=base+.50*(mask-weighted('moved')),
                       no_t5=base+.50*(weighted('isolated_mask')-weighted('isolated_perm')),
                       sequence=base+.50*(weighted('sequence')-perm),
                       traditional=base+.50*(weighted('alignment')-perm),
                       sequence_only=base+.50*weighted('sequence'),
                       concordant=base+.25*(live+weighted('isolated_mask')-weighted('isolated_perm')),
                       partial=base+.25*live,extension=base+.75*live,
                       original_average=.5*(older['uncovered_protein']+base+.5*live),
                       stable_order=older['protected_mix']+.50*live,
                       local_conditional=older['conditional_mixture']+.50*live,
                       aligned_prior=older['bank_aligned']+.50*live)
        return methods
    random1,random2,r1,r2,roll=map(weighted,ANNOTATION)
    random=(random1+random2)*.5
    residue=(r1+r2)*.5
    group=(random+residue+roll)/3.
    for name,control in zip(ANNOTATION,[random1,random2,r1,r2,roll],strict=True):
        methods[name]=base+.5*(mask-control)
    methods.update(independent=base+.5*(mask-random),strict=base+.5*(mask-residue),
                   mean_control=base+.50*(mask-group),
                   real_minus_random=base+.50*(intact-random),real_minus_strict=base+.50*(intact-residue),
                   real_minus_rotated=base+.50*(intact-roll),original_control=base+.50*live,
                   different=base+.50*(residue-random),
                   averaged=base+.50*(mask-(random*2.+perm)/3.),
                   extension=base+.75*(mask-random),restricted=base+.25*(mask-random),
                   history=base+.50*(mask-(2*random+perm+roll+2*residue)/6.),
                   combination=base+.25*(mask-.5*perm-.5*random)+.25*(intact-.5*perm-.5*random))
    return methods

def assess(ledger):
    records={r['key']:r for r in ledger};assert len(records)==96
    result={}
    for sd,(z,earlier)in DATA.items():
        h={}
        for c in range(16):
            k=f'{sd}_{c:02d}'
            p=array(gallery.verified(RUNNER/'blocks'/(k+'.npz'),records[k]['forecast']))
            _,j=cut(z['fold'],c)
            np.testing.assert_array_equal(p.pop('held'),j)
            for key,b in p.items():
                value=h.setdefault(key,np.full((len(z['y']),4),np.nan))
                assert np.isnan(value[j]).all()
                value[j]=b
        assert all(np.isfinite(u).all()for u in h.values())
        result[sd]=z,describe(earlier,h)
    primary='replicated' if PLAN=='repeat' else 'independent'
    controls=['wide','bank_integrated','uncovered_protein','ordered','with_mask','exposed']
    controls+=(['traditional','no_t5','thinned','sequence_only','moved']if PLAN=='repeat'
               else ['replicated','real_minus_random','strict','real_minus_strict'])
    sign_report(TAG,RUNNER,result,primary,CODE,ledger,controls)
    q=RUNNER/'report'/TAG
    t={r['method']:r for r in csv.DictReader((q/'summary.tsv').open(),delimiter='\t')}
    assert abs(float(t[primary]['within_protein'])-float(t['wide']['within_protein']))<1.e-8
    log('PASSED',primary)

def main(mode):
    global RUNNER,WEIGHTS,PLAN,TASKS,CODE,DATA,NEW,A,CHECK
    PLAN=mode
    assert PLAN in ('repeat','annotation')
    RUNNER=RUN/(mode+'_profiles_a')
    WEIGHTS=ROOT20/'models/crossed'/(mode+'_profiles_a')
    TASKS=CASES if PLAN=='repeat' else CASES[:4]
    pin=RUN/'profile_a/report'/TAG
    signed=gallery.record(pin/'verified.json',PROFILE)
    X=array(gallery.verified(pin/'forecasts.npz',signed['files']['forecasts.npz']))
    s.BANK,DATA=s.load()
    for sd,(z,g)in DATA.items():
        np.testing.assert_array_equal(z['fold'],X['fold'+str(sd)])
        previous=dict(zip(X['names'].tolist(),X[str(sd)].T,strict=True))
        np.testing.assert_array_equal(previous['wide'],g['wide'])
        for k in ['uncovered_protein','uncovered_pair','ordered_protein']:
            g[k]=previous[k]
    CODE={k:sha(ROOT/k)for k in CODES}
    if PLAN=='repeat':
        A,CHECK=views(TAG,['prot_local'])
        assert A['prot_local'].shape==(1231,1231)
    else:
        base=ROOT20/'inputs/annotation_controls'
        v=get(base/'verified.json');CHECK=sha(base/'verified.json')
        assert v['spec']['methods']==ANNOTATION and v['spec']['previous']==gallery.SP and not v['assay_information']
        for k,h in v['spec']['program'].items():
            gallery.verified(ROOT/k,h)
            CODE[k]=h
        f=array(gallery.verified(base/'bindingdb.npz',v['output']))
        np.testing.assert_array_equal(f['available'],s.BANK.available)
        assert f['changed'].sum(0).tolist()==v['replacements']
        NEW=f['x']
        assert digest(f['keys'])==v['axis'] and NEW.shape==(1231,5,4,1280)and np.isfinite(NEW).all()
    tasks=[(sd,c)for sd in SEEDS for c in range(16)]
    with ProcessPoolExecutor(max_workers=min(THREADS,24),mp_context=mp.get_context('fork')) as pool:
        ledger=list(pool.map(worker,tasks))
    assess(ledger)
if __name__=='__main__':
    with threadpool_limits(1):main(sys.argv[1])
