"""Paired size interactions and equivalent-neighbour checks.

One record per eligible query in each contrast, even where there are
three physical partitions. For a restricted contrast, retain only those
small partitions satisfying the stated condition before averaging that
molecule's effects. Repeat the full forecast once per retained molecule.
"""
from clock_scales22 import *
from receptor_course22 import batch_random
from receptor_assess22 import applies
from concurrent.futures import ThreadPoolExecutor

SCALES='ebf24f7c9cb0d5fa7fc164818a581a9ea469b3d7c03e8a204a991d8d5f362c8a'
RESULT='1083e8b65c8f2d5d7441971519ed892cd4c32e5da669540c4a8cab633fc1835c'
def read_document(p,pin):
    assert sha(p)==pin
    return json.loads(gzip.decompress(p.read_bytes()))
def load_scores(home,registry,study,bank):
    observations={};absent={}
    for case,proof in registry['signals'][study].items():
        path=home/(study+'_'+case+'_orders.npz')
        assert sha(path)==proof['ordered']
        with np.load(path,allow_pickle=False)as arr:
            absent[case]=arr['isolated']
            assert absent[case].sum()==proof['identical']
            signed={k:arr[k]for k in proof['records']}
            for k,t in signed.items():assert digest(t)==proof['records'][k]
        observations[case]={k:score(bank,v)for k,v in signed.items()}
        EQ(signed['far'][absent[case]],signed['message'][absent[case]])
    assert set(observations)==set(CASES)
    return observations,absent
def panels(bank,results,absent,ref):
    group,cluster=np.unique(bank.clusters['chemistry'],return_inverse=True)
    assert len(group)==1322
    cluster=cluster.ravel()
    sums=lambda x:np.bincount(cluster,weights=x,minlength=len(group))
    cols=[];den=[];rows=[]
    for label,pair in [('extra',('full_product_limited','union_product_limited')),
        ('open',('union_product_limited','union_product_opened')),
        ('combined',('message','union_product_opened')),
        ('penalized',('message','union_safeguard_opened'))]:
        a,b=pair
        for metric in ['map10','choice','recall10','a1','a10','w10']:
            ok=applies(bank,metric)
            delta={t:r[b][metric].astype('f8')-r[a][metric]for t,r in results.items()}
            for code in ['small','medium']:
                labels=[code+'_'+str(i)for i in (1,2,3)]
                dropped=np.stack([absent[i]for i in labels])
                changed=np.stack([delta[i]for i in labels])
                identical=absent['full'][None,:]
                assert not ((~dropped)&identical).any()
                for tag,subset in [('all',np.ones_like(dropped)),('both',~dropped),
                  ('reduced_only',dropped&~identical),('neither',dropped&identical)]:
                    if tag!='all'and (metric!='map10'or label!='extra'):continue
                    count=subset.sum(0)
                    index=ok&(count>0)
                    partial=(changed*subset).sum(0)/np.maximum(count,1)
                    complete=delta['full']
                    if tag=='all':
                        for key,data0 in [('full',complete),(code,partial)]:
                            p=ref['table'][key+'_'+a+'__'+key+'_'+b][metric]
                            assert abs(p['effect']-data0[index].mean())<1.e-10
                    row=dict(contrast=label,metric=metric,size=code,condition=tag,n=int(index.sum()),
                        groups=int(np.unique(cluster[index]).size),incidences=int(count[index].sum()),
                        full=complete[index].mean(),reduced=partial[index].mean())
                    for k,field in [('full',complete),('reduced',partial),('gap',complete-partial)]:
                        z=field*index
                        row[k]=z.sum()/index.sum()
                        cols.append(sums(z));den.append(sums(index))
                    rows.append(row)
    # Draw entire chemical groups jointly for every size, policy and arm.
    top=np.column_stack(cols);bottom=np.column_stack(den);count=len(group)
    rsets=np.random.SeedSequence(802771).spawn(64)
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=10)as pool:
        issued=[pool.submit(batch_random,s,64,count,top,bottom)for s in rsets]
        outcome=np.concatenate([p.result()for p in issued])
    assert np.max(np.abs(outcome[:,0::3]-outcome[:,1::3]-outcome[:,2::3]))<1.e-10
    for i,row in enumerate(rows):
        for j,k in enumerate(('full','reduced','gap')):
            sample=outcome[:,3*i+j];lo,hi=np.quantile(sample,[.025,.975])
            row[k+'_lo']=lo;row[k+'_hi']=hi;row[k+'_se']=np.std(sample,ddof=1)
    return dict(rows=rows,draws=4096,replicates=digest(outcome))
def main():
    torch.set_num_threads(1);home=folder('rkScalesB')[0]
    dest=folder(os.environ['UNIT'])[0];dest.mkdir(exist_ok=True,parents=True)
    study=read_document(home/'registered.json.gz',SCALES)
    initial=read_document(home/'summary.json.gz',RESULT)
    assert study['code']==sha(Path(__file__).with_name('clock_scales22.py'))
    assert initial['registration']==SCALES and not study['outcomes']
    d=registered();bank=evaluate_bank(d,FUTURE)
    effects={}
    for name in ('Guard','Dated'):
        scores,isolated=load_scores(home,study,name,bank)
        effects[name]=panels(bank,scores,isolated,initial['grade'][name]['bootstrap'])
        log('graded',name,len(effects[name]['rows']))
    log('complete',seal(dest/'interactions.json.gz',dict(source=sha(Path(__file__)),forecasts=SCALES,
            initial=RESULT,arms=effects)))
if __name__=='__main__':main()
