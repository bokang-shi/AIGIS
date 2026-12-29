"""Attach the four agreed co-active forecast arrays without assay contacts."""
from vault import *
PRIOR='142cbd0667063f3e6e0846d6f4e3d62b15a8805cfd478a29db7cfd0af9d75641'
PLANS=[('ind','76de93af7b4aa5bb82aa7836fcb72c51fc3d5be335cd92acfa9e3f6dc6e8814a',
   'v14_real_1_2_160_0_3','balanced_real_1_2_160_0_3'),
   ('joint','b693497443fcdd04469f6823c1f573584e5ad8419ac7a5819c5462e76b4e8748',
   'v14_real_3_2_45_0_3','balanced_real_3_2_45_0_3')]
def run():
    base=OUT/'retrospective/menus'
    v=read(check(base/'orders_v14.npz',PRIOR),'q','axis','fold','target','balanced')
    arrays={k:v[k]for k in ('q','axis','fold')}
    eq(v['q'],np.delete(np.arange(18324),15874))
    columns={k:[]for k in ('target','balanced')};signatures={}
    for j,(mode,digest,a,b)in enumerate(PLANS):
        record=read(check(ARCHIVE/'multiyear_rkOptimizeA'/(mode+'_selected.npz'),digest),'axis','q',a,b)
        for key in ('axis','q'):eq(v[key],record[key])
        record['initial']=v['target'][:,j]
        eq(record['initial'][:,0],v['balanced'][:,j,0])
        for key,name in [('target',a),('balanced',b)]:
            order0=record[name]
            checkorder(order0,v['axis']);eq(order0[:,0],record['initial'][:,0])
            columns[key].append(order0)
        signatures[mode]={k:sig(record[k])for k in ('initial',a,b)}
    for k,vv in columns.items():
        arrays[k]=np.stack(vv,axis=1).astype('i2')
        assert arrays[k].shape==(18323,2,10)
    dest=base/'orders_v15.npz'
    if dest.exists():
        old=read(dest)
        assert sorted(old)==sorted(arrays)
        for k,z in arrays.items():eq(old[k],z)
    else:npz(dest,**arrays)
    manifest=dict(source=sha(Path(__file__)),packet=sha(dest),labels=False,
         fields={k:sig(v)for k,v in arrays.items()},reference=PRIOR,programs=PLANS,
         policies=signatures,roles=['ind','joint'],keys=['target','balanced'])
    if dest.with_suffix('.json').is_file():
        assert file(dest.with_suffix('.json'))==json.loads(json.dumps(manifest))
    else:report(dest.with_suffix('.json'),manifest)
    print(sha(dest),dest.stat().st_size,sha(dest.with_suffix('.json')),manifest['fields'])
if __name__=='__main__':run()
