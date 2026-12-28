"""Fresh upstream plus dated overlay verification. No response file access."""
import os,time,sys
import numpy as np
import torch
import admit20 as c
import neural_sanity20 as demo
import combine_live20 as co
import expert_orders20 as ep
import wave_consensus20 as w
import wave_live20 as wave

VERSION='a8e75efaf01c5137'
SET='285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed'
FEATURES='725cf989e8c027af22145f24091dee8c3db4614d00db00cf7f602accfe2acade'
PACKETS={
    'nFullStack':('342886.pbs-8','df4e8e382f5ff4b0c5b69d6ce0cec36e69dab47b1637b0f547da130676eba83c'),
    'nFullPrior':('342885.pbs-8','07eac7e50098380b3bce2cbc39438c6c8ac333400aa33d5de5fd3421c2bcb153')
}
def fresh():
    features=None;streams={}
    for name,(job,stamp) in PACKETS.items():
        base=c.XX/'results/native'/name/VERSION/job
        info=c.note(base/'summary.json',stamp)
        assert info['features']==FEATURES
        if features is None:
            features=c.read(c.pin(base/'features.npz',FEATURES),'q','native','names','x')
        z=c.read(c.pin(base/'issued.npz',info['issued']),'q','native','fp','blocked',
                 'registered__utility','registered__entry','order__registered_dominance')
        c.eq(features['q'],z['q']);c.eq(features['native'],z['native'])
        streams[name]=z
    first,other=streams.values()
    for key in ('q','native','fp','blocked'):c.eq(first[key],other[key])
    assert len(first['q'])==4581 and len(np.unique(first['q']))==4581 and 15874 not in first['q']
    return features,streams

from types import SimpleNamespace as NS
import corroboration20 as screen
from threadpoolctl import threadpool_limits
FILES=('fresh_policy20.py','neural_sanity20.py','combine_live20.py','FRESH_4581.md')
def bases(gallery,z,ten,ids,utility):
    leader=w.apply(gallery,z,ids,utility,ten)
    support=w.weights(gallery.eligible,gallery.sc.obj.support)[ten]
    target=np.searchsorted(gallery.eligible,ten)
    r=np.arange(len(ids))[:,None]
    score={k:z.raw[r,target,i]for i,k in enumerate(z.names)}
    match=ids[:,None,:]==ten[:,:,None]
    visible=match.any(2)
    u=utility[r,match.argmax(2)].astype('f')
    gap=np.where(visible[:,1:]&visible[:,:-1],np.maximum(.04,u[:,:-1]-u[:,1:]),.25)
    start=-np.cumsum(np.column_stack((np.zeros(len(ids),'f'),gap)),axis=1)
    d=NS(current=ten,r=r,visible=visible)
    move=score['biology']-score['direct']
    value=start+.2*support.astype('f')*move.clip(-3.,3.)
    def prefer(x):return x[:,:,None]>x[:,None,:]
    seq=prefer(score['sequence']-score['direct'])
    localized=prefer(score['annotation']-score['direct'])
    sign=prefer(score['biology']-score['rotation'])
    false=prefer(score['matched']-score['direct'])&prefer(score['reassigned']-score['direct'])
    c.eq(leader,screen.adjacent(d,value,seq&localized&sign))
    return dict(initial=ten,agreement=leader,placebo=screen.adjacent(d,value,false),
                support=screen.order(d,value))
def edits(choices,position,prior,estimates):
    r=ep.plans()['probability_strict']
    out={}
    for key,ten in prior.items():
        out[key]=ten
        state=ep.base(position,choices['registered__utility'],choices['registered__entry'],ten)
        for mode,pred in estimates.items():
            if mode!='fused' and key not in ('initial','agreement'):continue
            layer=ep.gate(pred)
            values=ep.generate(state,dict(fused=layer),dict(probability=layer.mark),r)
            c.eq(values[:,:3],ten[:,:3])
            out[key+'_'+mode]=values
    return out
@torch.inference_mode()
def call(app,feature,streams,rows):
    first=streams['nFullStack']
    fp=first['fp'][rows]
    clear=~first['blocked'][rows]
    native=first['native'][rows]
    x=feature['x'][rows]
    raw=app.g.offer(fp,clear,native=native,rank=True,batch=24,role=0)
    d=app.checked(fp,clear,native,x,feature['names'],first['order__registered_dominance'][rows],0)
    c.eq(raw.positions,d.address)
    c.eq(raw.ids,d.ids)
    if not len(raw.positions):raise AssertionError('Fixture requires eligible molecules')
    estimates={}
    for name in ('fused','source','decoy'):
        estimates[name]=app.forecasts(raw.ids,x[raw.positions],raw.context,d.folds,name)
    output={}
    for stream,packet in streams.items():
        index=rows[raw.positions]
        starter=packet['order__registered_dominance'][rows]
        choices={key:packet[key][index]for key in ('registered__utility','registered__entry')}
        # z is compacted for eligible-only cells so the caller never changes a vetoed query.
        compact=NS(**{**vars(raw),'positions':np.arange(len(index)),'use':np.ones(len(index),bool)})
        prior=bases(app.g,compact,starter[raw.positions],native[raw.positions],choices['registered__utility'])
        acts=edits(choices,native[raw.positions],prior,estimates)
        for name,result in acts.items():
            out=starter.copy();out[raw.positions]=result
            c.eq(out[~raw.use],starter[~raw.use])
            output[stream+'__'+name]=out
    return output,raw.use
def issue(trial):
    assert c.REMOTE
    n=1 if trial else 4
    slot=0 if trial else int(os.environ['SLOT'])-1
    assert 0<=slot<n
    feature,streams=fresh()
    engine=c.archive();x,_,q=c.roster(engine)
    c.eq(np.sort(feature['q']),q[x['fold'][q]==0])
    gallery=wave.Gallery(demo.GALLERY,threads=c.THREADS)
    app=co.Agreement(gallery,c.XX/'workstation/admission/expert_A/trained',SET)
    task=feature['q']
    use=np.arange(0,len(task),53)if trial else np.array_split(np.arange(len(task)),n)[slot]
    result={'q':task[use],'selected':np.empty(len(use),bool)}
    start=time.perf_counter()
    for i in range(0,len(use),24):
        s=slice(i,i+24);ids=use[s]
        variants,good=call(app,feature,streams,ids)
        if not i:
            where=np.flatnonzero(good)
            probes=where[[4,3,7,4,1]]
            for checks in (probes,probes[:1]):
                seen,safe=call(app,feature,streams,ids[checks])
                c.eq(safe,good[checks])
                for k,a in seen.items():c.eq(a,variants[k][checks])
            # The optimized shared-feature path must equal the unshared entry point.
            for name,z in streams.items():
                ix=ids[probes]
                live=app.predict(z['fp'][ix],~z['blocked'][ix],z['native'][ix],feature['x'][ix],
                     feature['names'],z['registered__entry'][ix],z['registered__utility'][ix],
                     z['order__registered_dominance'][ix],role=0,batch=3)
                c.eq(live.order,variants[name+'__agreement_fused'][probes])
            for k in variants:result[k]=np.empty((len(use),10),'i2')
            c.log('FRESH REPLAY',slot,len(variants),len(probes))
        for k,a in variants.items():result[k][s]=a
        result['selected'][s]=good
        if i%192==0:c.log('FRESH BATCH',slot,i,len(ids),round((time.perf_counter()-start)*len(use)/(i+len(ids)),1))
    tag='fresh_trial' if trial else 'fresh_A'
    dest=c.STORE/tag/os.environ['PBS_JOBID']/str(slot)
    digest=c.store(dest/'orders.npz',result)
    stamp=c.save(dest/'signed.json',dict(role=0,raw={k:list(v)for k,v in PACKETS.items()},forecast=SET,gallery=demo.GALLERY,
         responses=False,source=c.code(FILES),test=trial,slot=slot,digest=digest,fields={k:c.sig(v)for k,v in result.items()}))
    c.log('NEW MOLECULES',slot,stamp,digest,len(use),int(result['selected'].sum()))
if __name__=='__main__':
    torch.set_num_threads(c.THREADS);torch.set_num_interop_threads(1)
    assert sys.argv[1]in ('pilot','full')
    with threadpool_limits(limits=1,user_api='blas'):issue(sys.argv[1]=='pilot')
