"""Selection at the complete molecular kernel. Keep the prescribed order for ranks 1–3."""
from contrast20 import *
import contrast20 as original

ROOT=prior.HOME/'results/biology/selection_a'
MARGINS=prior.ARCHIVE/'nDualIssue/0fc05e2e67295671/346190.pbs-8'
SOURCE='27331c99b87ba94c4eb9429d1f2468c582a3accf3a83046076e35db3fc54bc9c'
LIBRARY=prior.HOME/'results/joint/kernel_libraries/da9d076d4d58d20a/346264.pbs-8'
PINS=["d9bfb672adf6445a0e958b2e635e9f8475b49aae1351fda3fa8791e8dd2e51f2","ac2b6eb92754fea17b1b2c3e59be21afb6dbbce30724f1e2e1b50bba595d0747","18a7ca97bf3c9f04e80e1a4cfd2f903b1c4ea4e7778dabaaafa61bebd86b72c4","affdfb034dbf40761e9dab6becf3839e6e9f42bbba269aa2e7273795ecb9416a"]

def code():
    return {**original.code(),**{k:prior.sha(Path(__file__).with_name(k))
        for k in ('kernel_selection20.py','KERNEL_SELECTION.md')}}

def decisions(panel,raw,a,w,pair,scale):
    arms=original.decisions(panel,raw,a,w,pair)
    inv=pair.transpose(0,2,1)
    agree=np.clip((pair-.24)/.26,0,1)*np.clip((pair-inv)/.15,0,1)
    positive=agree.max(2)
    contrary=agree.max(1)
    risk=np.minimum(np.clip((w-.24)/.26,0,1),np.clip((w-a)/.15,0,1))
    def choose(score):
        score=score.copy()
        score[:,:3]=1e4-np.arange(3)
        out=np.take_along_axis(panel,np.argsort(-score,axis=1,kind='stable')[:,:10],axis=1)
        np.testing.assert_array_equal(out[:,:3],panel[:,:3])
        return out
    for k,r in [('risk',risk),('common',np.minimum(risk,contrary)),
                ('opposed',np.maximum(0,contrary-positive)),('paired',contrary)]:
        if k in ('common','opposed'):arms[k]=choose(raw-1.6*r)
        arms['spacing_'+k]=choose(scale-1.6*r)
    return arms

def main():
    tic=time.monotonic();dest=ROOT/os.environ['PBS_JOBID']
    doc=json.loads(prior.verify(MARGINS/'summary.json',SOURCE).read_bytes())
    assert doc['measurements']==0 and not doc['peer']
    with np.load(prior.verify(MARGINS/'scores.npz',doc['scores']))as f:
        q=f['q'];roles=f['fold'];axis=f['eligible'];scores=f['assigned']
        ids=f['candidates'][:,doc['mapping']['assigned']]
    assert scores.shape==ids.shape==(18323,112)and np.isfinite(scores).all()
    order=np.argsort(-scores,axis=1,kind='stable')
    ids=np.take_along_axis(ids,order,axis=1)
    scores=log_expit(np.take_along_axis(scores,order,axis=1))
    scan=prior.kernel();contrast=kernel()
    bank=gates.historical();refs=gates.references('late',axis);support=index(axis)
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
            joint=h['kernel_relay']
        ix2=np.argsort((ids[ix,:,None]==joint[:,None,:]).any(2),axis=1,kind='stable')[:,:WIDTH-10]
        more=np.take_along_axis(ids[ix],ix2,axis=1)
        whole=np.column_stack((joint,more))
        for name,targets,v in [('independent',ids[ix,:WIDTH],scores[ix,:WIDTH]),
                               ('joint',whole,-np.log1p(np.arange(WIDTH))[None].repeat(len(ix),0))]:
            keys=np.searchsorted(axis,targets).astype('i4')
            np.testing.assert_array_equal(axis[keys],targets)
            assert np.all(np.diff(np.sort(keys,1),axis=1)>0)
            def compute(ss):
                block=np.ascontiguousarray(keys[ss]);query=np.ascontiguousarray(fp[ss])
                n=len(query);mask=np.zeros((n,len(axis)),bool);pos=np.arange(n)[:,None]
                mask[pos,block]=True
                a,w=[x[pos,block]for x in gates.compare(query,mask,bank,refs,scan)]
                pairs=np.zeros((n,WIDTH,WIDTH),'f')
                data=(query,bank[0],prior.COUNTS[query].sum(1,dtype='i4'),bank[1],block,*support,pairs)
                assert len(data)==11 and all(z.flags.c_contiguous for z in data)
                assert query.dtype==bank[0].dtype==np.uint8 and all(y.dtype==np.int32 for y in data[2:-1])
                contrast(n,WIDTH,len(axis),*[int(x.ctypes.data)for x in data])
                return decisions(targets[ss],v[ss],a,w,pairs,scores[ix,:WIDTH][ss]),int(np.count_nonzero(pairs))
            answers,hits=compute(slice(None))
            for small in (np.arange(12)[::-1],np.array([12])):
                z,_=compute(small)
                for arm,a in answers.items():np.testing.assert_array_equal(a[small],z[arm])
            label=name+str(k);p=dest/(label+'.npz')
            with p.open('xb')as g:np.savez_compressed(g,ids=idx,axis=axis,**answers)
            records[label]=dict(output=prior.sha(p),inputs=provenance,historical_preferences=hits,n=len(idx))
            print(label,len(idx),hits,round(time.monotonic()-tic,3),flush=True)
    manifest=dest/'sealed.json'
    manifest.write_text(json.dumps(dict(archives=[SOURCE,*PINS],sources=code(),records=records,arms=list(answers),
                                       labels=False,refit=False),sort_keys=True))
    print('SEALED',prior.sha(manifest),flush=True)
if __name__=='__main__':main()
