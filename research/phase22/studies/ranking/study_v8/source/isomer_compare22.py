"""Assessment after blind replay, including the signed and fixed-pair endpoints.

Discrimination on fixed receptor pairs asks whether the method recognises
which of two molecules has the opposite preference. The within-molecule
score answers a different question and weights every mixed molecule once.
"""
from isomer_blind22 import signed_inputs,BLIND
from isomer_offer22 import pair_cards,full
from isomer_experts22 import agreement
from extended_window22 import questions,TESTS
from readout import *
from types import SimpleNamespace as NS
import argparse
def unsigned():
    z,pin=signed_inputs()
    p=BLIND/'issues.json'
    m=file(p);check(HERE/'isomer_experts22.py',m['model'])
    assert m['input']==pin and m['script']==sha(HERE/'isomer_blind22.py')
    v=read(check(p.with_suffix('.npz'),m['packet']))
    z.x=v['forecasts'];z.a=v['diagnostics'];z.names=v['names'];z.conditions=v['fields']
    assert sig(z.x)==m['scores']
    z.key=np.repeat(z.pair,np.diff(z.requests))*N+z.query
    assert len(z.key)==m['calls']and np.all(np.diff(z.key)>0)
    src=full();eq(src.names,z.names)
    together,initial,probe=np.intersect1d(src.key,z.key,assume_unique=True,return_indices=True)
    # A change in the batch changes the BLAS blocking. Rounding around a
    # kernel tie can affect the identity of an equidistant nearest ligand.
    keep=src.names!='signed_peak'
    change=np.abs(src.x[initial][:,keep]-z.x[probe][:,keep])
    assert np.max(change/(1.+np.abs(src.x[initial][:,keep])))<.0003
    validation=dict(overlap=len(together),previous=src.receipt,
         max_margin=float(np.max(change[:,0])),max_abs=float(np.max(change)))
    return z,sha(p),validation
def competitors(names):
    d=questions();outs={};provenance={}
    for name in names:
        p=TESTS/(name+'.json');m=file(p)
        assert m['source']==sha(HERE/'extended_replay22.py')and m['input']==d.doc
        x=read(check(p.with_suffix('.npz'),m['files']))['values']
        assert x.shape==(len(d.keys),8)and sig(x)==m['rows']
        outs[name]=x[:,2].astype('f8')
        provenance[name]=sha(p)
    p=TESTS/'response.json';m=file(p)
    assert m['source']==sha(HERE/'extended_response22.py')and m['columns']==['sign','potency']
    r=read(check(p.with_suffix('.npz'),m['file']))
    assert sig(r['keys'])==m['keys']
    idx=np.searchsorted(r['keys'],d.keys);eq(r['keys'][idx],d.keys)
    columns=[]
    for key,c in m['models'].items():
        assert sig(r[key])==c['values']
        out=r[key][idx,0].astype('f8');columns.append(out)
        if key=='strict':outs['response']=out
    outs['average_response']=np.mean(columns,axis=0)
    outs['dual']=.5*(outs['response']+outs['common'])
    provenance['prior']=sha(p)
    return d,outs,provenance
def links(h,d):
    positive=np.isin(d.keys,h.acc[0]);negative=np.isin(d.keys,h.acc[1])
    assert np.all(positive^negative)
    q=d.keys//P;t=d.keys%P
    first=np.flatnonzero(positive);second=np.flatnonzero(negative)
    start=np.searchsorted(q[second],q[first])
    num=np.searchsorted(q[second],q[first],'right')-start
    left=np.repeat(first,num);right=second[np.arange(len(left))+np.repeat(start+num-num.cumsum(),num)]
    eq(q[left],q[right]);assert len(left)==10753 and len(np.unique(q[left]))==6119
    smaller=np.minimum(t[left],t[right]);larger=np.maximum(t[left],t[right])
    order=np.where(t[left]<t[right],1.,-1.)
    return NS(q=q[left],pair=smaller*P+larger,direction=order,left=left,right=right)
def assess_reversible(h,p,forecasts,mask,reference):
    entry={}
    for floor in (1,3,10):
        panels=[];weights=[];units=[];rows={k:[]for k in forecasts}
        opposite=np.intersect1d(p.pair[(p.direction>0)&mask],p.pair[(p.direction<0)&mask])
        for key in opposite:
            a=np.flatnonzero(mask&(p.pair==key));y=p.direction[a]
            n=int((y>0).sum());m=len(a)-n
            if min(n,m)<floor:continue
            weights.append(n*m);units.extend(a.tolist())
            panels.append(key)
            for k,v in forecasts.items():rows[k].append(agreement(y,v[a]*y))
        if len(panels)<2:continue
        units=np.asarray(units)
        base=np.asarray(rows[reference]);values={}
        for k,r in rows.items():
            raw=np.asarray(r)
            values[k]=dict(mean=raw.mean(),by_molecule_comparison=np.average(raw,weights=weights),
                    paired_by_receptor_pair=paired(base-raw,np.asarray(panels)))
        entry[str(floor)]=dict(n_pairs=len(panels),calls=len(units),contrasts=sum(weights),
            molecules=len(np.unique(p.q[units])),groups=len(np.unique(h.groups[p.q[units]])),
            reference=reference,estimates=values)
    return entry
def accuracy(h,p,forecasts,mask,reference):
    q,loc,n=np.unique(p.q[mask],return_counts=True,return_inverse=True)
    group=h.groups[q]
    def score(x):return np.bincount(loc,weights=.5+.5*np.sign(x[mask]))/n
    ref=score(forecasts[reference]);out={}
    for k,v in forecasts.items():
        values=score(v)
        out[k]=dict(mean=values.mean(),paired_by_group=paired(ref-values,group),
               wins=int((ref>values).sum()),losses=int((ref<values).sum()))
    return dict(molecules=len(q),groups=len(np.unique(group)),calls=int(mask.sum()),
        target_pairs=len(np.unique(p.pair[mask])),reference=reference,estimates=out)
def main(names,label):
    z,model,batch=unsigned()
    d,others,receipts=competitors(names)
    h=Audit();p=links(h,d)
    address=p.pair*N+p.q
    i=np.searchsorted(z.key,address).clip(max=len(z.key)-1)
    matched=z.key[i]==address
    r,f=pair_cards(z)
    prior=(r['prior'][i]*p.direction)
    key={k:x[i]*p.direction for k,x in r.items()if k in ('primary','balanced','strict','local','prior','shape','pure')}
    v={k:data[p.left]-data[p.right]for k,data in others.items()}
    size=f['size'][i]
    small_count=np.minimum((1.+prior)*.5*(size+2.)-1.,(1.-prior)*.5*(size+2.)-1.)
    primary=matched&(size>=10)&(small_count>=1.99)
    valid=matched&(f['valid'][i]>0)
    area=f['auc'][i]
    # Convert the signed CP expectation to a contrast on the logit scale
    # before combining it with the response network. No scale is fitted.
    odds=lambda x:2.*np.arctanh(np.clip(x,-.96,.96))
    clip=odds(key['primary']);ratio=odds(prior)
    other={**v,**key}
    for a in ('common','response','dual'):
        for c in ['expert','residual']:
            add=clip if c=='expert'else clip-ratio
            gate=primary&(area>.64)&(f['nearness'][i]>.20)
            other[a+'_'+c]=v[a]+np.where(primary,add,0.)
            other[a+'_'+c+'_gated']=v[a]+.66*np.where(gate,add,0.)
    allmask=np.ones(len(matched),bool)
    selections={'all':allmask,'eligible':primary,'extended':matched,'strict':primary&valid,
          'high_cv':primary&(area>.8),'far':primary&(h.sim[p.q]<.4),'near':primary&(h.sim[p.q]>=.6)}
    scored={}
    for part,mask in selections.items():
        standalone=part!='all'
        reference='primary'if standalone else 'dual_expert'
        block=other if standalone else {k:t for k,t in other.items()if k not in key}
        if not mask.any():continue
        ac=accuracy(h,p,block,mask,reference)
        rv=assess_reversible(h,p,block,mask,reference)
        scored[part]=dict(within=ac,reverse=rv)
        keys=[k for k in ('primary','common','chemical','documented','response','dual','dual_expert','dual_residual','prior')if k in block]
        log(part,ac['molecules'],ac['calls'],' '.join(k+':'+str(round(ac['estimates'][k]['mean'],4)) for k in keys))
        if '1'in rv:
            log('reversal',rv['1']['n_pairs'],rv['1']['contrasts'],' '.join(k+':'+str(round(rv['1']['estimates'][k]['mean'],4))for k in keys))
    report(BLIND/(label+'.json'),dict(evaluator=sha(Path(__file__)),history=model,inputs=d.doc,bank=OBS,
         competitors=receipts,batch=batch,summary=scored,implementation=sha(HERE/'isomer_offer22.py')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('models',nargs='+')
    args=p.parse_args();main(args.models,args.label)
