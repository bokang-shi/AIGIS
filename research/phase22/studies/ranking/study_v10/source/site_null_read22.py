"""Summarise historical sign permutation controls after all orders are sealed."""
from site_post22 import *
def nulls():
    baseline=decode('scenario');h=Audit()
    src=PATH/'shuffled.json'
    info=file(src)
    check(HERE/'site_null22.py',info['code'])
    check(HERE/'portable/polar22.py',info['portable'])
    assert info['source']==register().source
    packet=read(check(src.with_suffix('.npz'),info['packet']))
    q=packet.pop('q');eq(q,baseline.q)
    n=int(info['trials']);m=len(info['filters'])
    results={}
    for key,arr in packet.items():
        applied=np.unpackbits(arr,axis=1,count=len(q),bitorder='little').astype(bool)
        assert applied.shape==(1+n*m,len(q))and sig(applied)==info['rows'][key]
        eq(applied[0],baseline.changes[key][0,baseline.tags.index('strict')])
        z=differences(h,baseline,key)
        measurements=[audit(h,z,q,v)for v in applied]
        actual=measurements[0];null={}
        for i,kind in enumerate(info['filters']):
            group=measurements[1+n*i:1+n*(i+1)]
            stats={}
            for field in ('map10','choice','active','weak','corrected','outside','changed'):
                values=np.asarray([x[field]for x in group])
                stats[field]=dict(actual=actual[field],mean=values.mean(),median=np.median(values),
                   low=np.min(values),high=np.max(values),ge=int((values>=actual[field]-1.e-12).sum()),
                   eq=int((np.abs(values-actual[field])<1.e-12).sum()))
            null[kind]=dict(scores=stats,all=group)
            a=stats['map10'];print(key,kind,round(a['actual'],7),round(a['mean'],7),a['ge'],a['eq'])
        results[key]=null
    focal=info['eligible'][str(513*P+711)]
    report(PATH/'permutations.json',dict(code=sha(Path(__file__)),study=sha(src),bank=BANK,base=baseline.seal,
             trials=n,counts=focal,methods=results,script=sha(HERE/'site_post22.py')))
if __name__=='__main__':nulls()
