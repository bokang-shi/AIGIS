"""Use one fixed weak-neighbour rule on the two-calibration estimate."""
import kernel_selection20 as baseline
from kernel_selection20 import gates, prior, WIDTH, MARGINS, SOURCE, np, Path, os, json, log_expit

ROOT=prior.HOME/'results/biology/ensemble_a'
LIBRARY=prior.HOME/'results/joint/new_edges/13612ac2d0d195f8/346319.pbs-8'
PINS=['6bad0d816b09b5dfda9daaad14470b928afa07ffed82d019ee196c3e1cd243a8',
      'b6f358584f4bf829fee6ca11f7b059909a6ba53f417db7c45db62fc2a4cc2980',
      '0facd448b96c795cb6aa9bb4ccde3d567eb121f89a828220ef0c59ea9236515e',
      '14677e5cda1f917ea555273ad130a66868eb688d37d8c7bf947c18cf7e5560e4']
REF=baseline.ROOT/'346297.pbs-8'
SEAL='6b81974ed6330b3c9c078efa31d86f35faeb7f7533253b8f3811493536544ec8'
def code():
    return {**baseline.code(),**{name:prior.sha(Path(__file__).with_name(name))
                for name in ('ENSEMBLE.md','ensemble20.py')}}
def decisions(panel,raw,a,w,old):
    base=panel[:,:10]
    def cost(x,y):
        return np.minimum(np.clip((x-.24)/.26,0,1),np.clip((x-y)/.15,0,1))
    def choose(r):
        order=raw-1.6*r
        order[:,:3]=1e4-np.arange(3)
        v=np.take_along_axis(panel,np.argsort(-order,axis=1,kind='stable')[:,:10],axis=1)
        np.testing.assert_array_equal(v[:,:3],base[:,:3])
        return v
    agree=(panel[:,:,None]==old[:,None,:]).any(2)
    # Limit exemptions to membership of the supplied ten. Keep the penalty on possible replacements.
    extra=np.arange(WIDTH)>=10
    r=cost(w,a)
    return dict(base=base,selective=choose(r),agreed=choose(r*(agree|extra)),
                novel=choose(r*(~agree|extra)),reverse=choose(cost(a,w)))

def main():
    dest=ROOT/os.environ['PBS_JOBID']
    doc=json.loads(prior.verify(MARGINS/'summary.json',SOURCE).read_bytes())
    assert doc['measurements']==0 and not doc['peer']
    old=json.loads(prior.verify(REF/'sealed.json',SEAL).read_bytes())
    assert not old['labels']
    with np.load(prior.verify(MARGINS/'scores.npz',doc['scores']))as f:
        q=f['q'];roles=f['fold'];axis=f['eligible'];scores=f['assigned']
        ids=f['candidates'][:,doc['mapping']['assigned']]
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    assert scores.shape==ids.shape==(18323,112)and np.isfinite(scores).all()
    order=np.argsort(-scores,axis=1,kind='stable')
    ids=np.take_along_axis(ids,order,axis=1)
    scores=log_expit(np.take_along_axis(scores,order[:,:WIDTH],axis=1))
    scan=prior.kernel();bank=gates.historical();refs=gates.references('late',axis)
    records={};dest.mkdir(exist_ok=False,parents=True)
    for k in range(4):
        idx,fp,t,prob,provenance=gates.read('late',k);del prob
        np.testing.assert_array_equal(axis,t)
        ix=np.searchsorted(q,idx);np.testing.assert_array_equal(q[ix],idx)
        assert np.all(roles[ix]==k)
        with np.load(prior.verify(LIBRARY/f'late_{k}_whole.npz',PINS[k]))as h:
            np.testing.assert_array_equal(h['q'],idx)
            np.testing.assert_array_equal(h['eligible'],axis)
            np.testing.assert_array_equal(h['kernel'],ids[ix,:10])
            for name,method,ref in [('independent','kernel','marginal'),('joint','kernel_relay','spacing_risk')]:
                label=name+str(k)
                base=h['average_'+name]
                oldten=h[method]
                with np.load(prior.verify(REF/(label+'.npz'),old['records'][label]['output']))as z:
                    np.testing.assert_array_equal(z['ids'],idx)
                    np.testing.assert_array_equal(z['base'],oldten)
                    previous=z[ref]
                extra=np.argsort((ids[ix,:,None]==base[:,None,:]).any(2),axis=1,kind='stable')[:,:WIDTH-10]
                panel=np.column_stack((base,np.take_along_axis(ids[ix],extra,axis=1)))
                keys=np.searchsorted(axis,panel).astype('i4')
                np.testing.assert_array_equal(axis[keys],panel)
                assert np.all(np.diff(np.sort(keys,1),axis=1)>0)
                mask=np.zeros((len(idx),len(axis)),bool);pos=np.arange(len(idx))[:,None]
                mask[pos,keys]=True
                a,w=[x[pos,keys]for x in gates.compare(fp,mask,bank,refs,scan)]
                orders=decisions(panel,scores[ix],a,w,oldten)
                for small in (np.arange(15)[::-1],np.array([66])):
                    sub=decisions(panel[small],scores[ix][small],a[small],w[small],oldten[small])
                    for arm,v in orders.items():np.testing.assert_array_equal(sub[arm],v[small])
                orders.update(kernel=oldten,kernel_selective=previous)
                p=dest/(label+'.npz')
                with p.open('xb')as g:np.savez_compressed(g,ids=idx,axis=axis,**orders)
                records[label]=dict(output=prior.sha(p),inputs=provenance,n=len(idx))
                print(label,len(idx),flush=True)
    manifest=dest/'sealed.json'
    manifest.write_text(json.dumps(dict(archives=[SOURCE,*PINS],sources=code(),records=records,arms=list(orders),
                labels=False,refit=False),sort_keys=True))
    print('SEALED',prior.sha(manifest),flush=True)
if __name__=='__main__':main()
