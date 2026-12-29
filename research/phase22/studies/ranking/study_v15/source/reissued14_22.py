"""Assemble eligible forecasts from fixed archives without opening assay outcomes."""
from vault import *
PRIOR='0f464aec13052f278c4b82b67582b22bf89ef44e7a2a2b27c5fb332a5292b90c'
PLANS=[('ind','08a6198bd9a31c7f0b94dbcd2e4f1ddfab9d0f690f652e64575690a3ddcf9c18',
   'compose_tempered_expert_93_3_recovery','single_several_0_4'),
   ('joint','bd400f20e382953bb10c81b332cbe19e87c821e6a696e0da3c1ac4469a33d5e5',
   'compose_mixed_broad_93_3_order','tempered_broad_280_1')]
def run():
    base=OUT/'retrospective/menus'
    v=read(check(base/'orders_v12.npz',PRIOR),'q','axis','fold','target')
    arrays={k:v[k]for k in ('q','axis','fold')}
    eq(v['q'],np.delete(np.arange(18324),15874))
    columns={k:[]for k in ('target','balanced')};signatures={}
    for j,(mode,digest,a,b)in enumerate(PLANS):
        record=read(check(ARCHIVE/'multiyear_rkCoalA'/(mode+'_selected.npz'),digest),'axis','q','initial',a,b)
        for key in ('axis','q'):eq(v[key],record[key])
        eq(v['target'][:,j],record['initial'])
        for key,name in [('target',a),('balanced',b)]:
            order0=record[name]
            checkorder(order0,v['axis']);eq(order0[:,0],record['initial'][:,0])
            columns[key].append(order0)
        signatures[mode]={k:sig(record[k])for k in ('initial',a,b)}
    for k,vv in columns.items():
        arrays[k]=np.stack(vv,axis=1).astype('i2')
        assert arrays[k].shape==(18323,2,10)
    dest=base/'orders_v14.npz'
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
