"""Post-issue leader movement in the reconstructed ordinal policy.

Read-only, declaration-specific numerical comparison. No labels or fitting.
Compares the ten-target assignment, dose preferences, competition, review and
compact arbitration from both sets of frozen scores on identical candidate sets.
Not a public predictor and never imported in a serving route.
"""
import argparse
import os
import sys
import json
from pathlib import Path

import numpy as np
from scipy.special import log_expit
from contract20 import check,need,sha,durable

BANK='fb9fa3b5e037a39fff59568fe2c2191c8d072a62b95b4d155edce6cc51482da9'
ALIGN='b68c8c6ec2b732b24fba4af62a9159c3c781a96f14526304e8caef1c2e6dd0e9'
MERIT='349a8be4751f10e05d8b2abcdbafebc93b92ba788469ed1c23269e0dd6a0ca68'
LEARN=['7d540ee85b9a63106c4e952f38177783264d81613152f47e123a3d955a6f2975',
       '90b50ac9a71de0dac278b48ed716bc208dd2b9483eb77925632c25fb4b77b7f7']
ANCHOR='a5d1c8eb8ccc7101f719e9ad75215f0649163ba79ab8c58193b9bee945f25111'
COST='b4630a9cf2023bca3a835b25f08c7039be6b8102b18eb14c72bbade52470c929'
REVIEW='14f89b6b107e3ba56bf3a58afeb9a670d633cb86b6c44e073f4b9a8b4a39ce39'
MEM={53731:'eea21713156d3604b73cf5b9b0acba255fefb1008d8004d19bc81496a5a700d5',
     110047:'7ec268f88dd7eac63b2c8d4e4d9a0c91b58c1bba4aa4417305d61dffaa939e26'}
MODULES={
    'refinement':'ee8883523d34418a6123296d2271e41e6b6ac4432ed745536099de7eea950628',
    'competition':'5a9ed23bb43ff9a52d09fb4a3ab6d3ea5dc4399a3abffd2651e4c14363f16ef6',
    'calibration':'615b73436033a3066c71b39b0aeae32e9e0b1b98e8065e0ffbf37577c6a5d24d',
    'dose':'b167bb65dd3cf0e3883aaad78a0004e7b34ac8937ea09bde898bb13406cecd9e',
    'admit':'fa24a92111282e1fdc33648fb5deb060f648e3c8e1ca842b9508af5728f190c6',
    'tournament19':'632048f41b651d0ab1adff808d6ae1b8c2322e87cff36b7409da98c86c13e398',
    'tournament_decide19':'d5f0b26c708f7be99edccd9562435676adb114314c9454b00e53b23b00f03f27'}
L,R=np.triu_indices(10,1)


def take(x,col):
    return np.take_along_axis(x,col,axis=1)


def subset(old,align,out):
    """Extract seven archived profile estimates for approved role zero only."""
    with np.load(check(align,ALIGN))as f:
        q=np.sort(f['rows'])
    need(len(q)==4581 and (np.diff(q)>0).all() and 15874 not in q,'Wrong scope')
    with np.load(check(old/'profiles/late_molecule_351711.npz',BANK))as f:
        r=np.searchsorted(f['q'],q)
        np.testing.assert_array_equal(f['q'][r],q)
        np.testing.assert_array_equal(f['fold'][r],np.zeros(len(q),'i4'))
        ids=f['native'][r]
        real=np.where(ids>=0,f['eligible'][np.maximum(ids,0)],-1)
        values=f['scores'][r,128:]
    need(values.shape==(len(q),72,7) and values.dtype=='f2','Incorrect source')
    with out.open('xb')as fh:
        np.savez_compressed(fh,q=q,ids=real.astype('i2'),values=values)
    return sha(out)


def compare(a,b):
    return dict(first=int((a[:,0]!=b[:,0]).sum()),
                sets=int((np.sort(a,1)!=np.sort(b,1)).any(1).sum()),
                lists=int((a!=b).any(1).sum()),slots=int((a!=b).sum()))


def restore(paths,q,ids):
    import lightgbm as lgb
    import tournament19,tournament_decide19,admit
    from aigis.phase17 import refinement,competition,calibration
    from aigis.phase15.molecular import dose
    for name,pin in MODULES.items():
        check(locals()[name].__file__,pin,lf=True)
    h=paths['XVIII'];g=paths['XIX']
    with np.load(check(g/'anchor/anchor.npz',ANCHOR))as f:
        challenge=f['challenge'][q]
    with np.load(check(h/'rank_packet.npz',COST))as f:
        qr,col=np.divmod(f['index'],2556)
        valid=np.isin(qr,q)
        costs=np.zeros((len(q),2556),'f')
        costs[np.searchsorted(q,qr[valid]),col[valid]]=f['value'][valid]
    with np.load(check(h/'review_scores.npz',REVIEW))as f:
        packet={k:f[k] if k=='eligible' else f[k][q] for k in f.files}
    fixed={'eligible','ids','full_ids','similarity'}
    params={k:packet[k]for k in fixed}
    for name in ('adapted','full','fusion','pairs'):
        params[name]={k[len(name)+1:]:z for k,z in packet.items() if k.startswith(name+'_')and k not in fixed}
    evidence=refinement.Evidence.from_scores(**params)
    raw=np.zeros((len(q),256,4),'f')
    for seed,pin in MEM.items():
        with np.load(check(h/'memory'/f'memory_full_0_{seed}.npz',pin))as z:
            need(tuple(z['tasks'])==('active','weak','conditional','recorded'),'Incorrect score axis')
            valid=z['ids']>=0
            lifted=np.zeros((*valid.shape,4),'f')
            lifted[valid]=z['prediction']
            r=np.searchsorted(z['q'],q)
            np.testing.assert_array_equal(z['q'][r],q)
            if seed==53731:other=z['ids'][r];source=z['src'][r]
            np.testing.assert_array_equal(other,z['ids'][r])
            np.testing.assert_array_equal(source,z['src'][r])
            raw+=lifted[r]/2.
    mixed=.61*log_expit(raw[:,:,0])+.39*(log_expit(raw[:,:,3])+log_expit(raw[:,:,2]))
    rule=admit.Rule('triage',5,2,.31)
    with np.load(check(paths['chemistry'],paths['digest']))as z:
        sub=np.searchsorted(z['q'],q)
        np.testing.assert_array_equal(z['q'][sub],q)
        named=z['ids'][sub]
        np.testing.assert_array_equal(np.sort(named,axis=1),np.sort(ids,axis=1))
        ix=(named[:,:,None]==ids[:,None,:]).argmax(1)
        np.testing.assert_array_equal(take(named,ix),ids)
        chemistry=z['values'][sub][np.arange(len(q))[:,None],ix]
    root=g/'switch/late_molecule_351711'
    gate=lgb.Booster(model_file=str(check(root/'0.txt',LEARN[0])))
    with np.load(check(root/'0.npz',LEARN[1]))as z:
        coef=z['weak']

    def run(entry,rank):
        prior,slots,val=calibration.select(ids,entry,rank)
        i,j=slots[:,L].astype('i4'),slots[:,R].astype('i4')
        lo=np.minimum(i,j)
        ix=lo*(2*72-1-lo)//2+abs(i-j)-1
        effect=(take(costs,ix)*np.sign(j-i)).astype('f')
        gaps=np.ascontiguousarray(val[:,L]-val[:,R]+4.5*effect,'f')
        used=take(slots,dose.solve(gaps))
        post=take(ids,used)
        exposed=take(ids,competition.exchange(used,challenge,protect=4,limit=3,cost=.46))
        reviewed=evidence.independent(exposed).astype('i2')
        memory=rule.apply(other,source,reviewed,dict(triage=mixed))
        valid,loc,p=tournament_decide19.positions(ids,rank,memory,np.ones(len(q),bool))
        x=chemistry[np.arange(len(ids))[:,None],loc]
        # Only role zero occurs. A missing head must fail if the solver
        # tries to apply any of the other three roles to these inputs.
        heads=[(gate,coef)]+[(None,None)]*3
        final,_=tournament_decide19.decide(memory,valid,p,x,heads,np.zeros(len(q),'i4'))
        return dict(selected=prior,dose=post,exchanged=exposed,reviewed=reviewed,
                    memory=memory,compact=final),val,gaps
    return run

CHEMICAL='d4739f2ac7548ea406864116a57f9c62466b4900ce069bfa6ee6c40789a0ae08'
CODE='73b3152268c7c596a02cc753a196d193dbbfb42edf154c4e1f5ed08bedcefa94'


def summarize_values(values):
    if not len(values):return None
    x=np.asarray(values,dtype='f8')
    return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(x.max()))


def report(paths,bundle,receipt,limited):
    path=bundle/'summary.json'
    doc=json.loads(check(path,receipt).read_text())
    expected=326 if limited else 4581
    need(doc['code']==CODE and doc['approved']==4581 and doc['rows']==expected and doc['limited']==limited and
         doc['policy']=='historical' and doc['acquisition']=='complete' and
         doc['activity_labels']==0 and doc['omitted_role']==0,'Wrong forecast')
    names=['q','native','registered__entry','registered__utility','order__registered_dominance',
           'order__registered_as_is','blocked']
    with np.load(check(bundle/'issued.npz',doc['issued']))as z:
        q,native,arrival,priority,registered,raw,blocked=[z[k]for k in names]
    need(len(q)==expected and (np.diff(q)>0).all() and not blocked.any()and 15874 not in q,
         'Changed receiver set')
    with np.load(check(paths['merit'],MERIT))as z:
        ix=np.searchsorted(z['q'],q)
        np.testing.assert_array_equal(z['q'][ix],q)
        ids,old_a,old_p,base,displayed=[z[k][ix]for k in ('ids','entry','utility','ungated','incumbent')]
    # Use only rows with an identical universe of offers. Transport supplied
    # scores by receptor, never by slot. The order of ties is held fixed.
    shared=(np.sort(ids,1)==np.sort(native,1)).all(1)
    excluded=~shared
    retained={k:v for k,v in zip(('exact','reordered'),(
         (ids==native).all(1)[shared],(ids!=native).any(1)[shared]))}
    issue=dict(rows=len(q),same_catalogue=int(shared.sum()),same_order=int(retained['exact'].sum()),
               changed_catalogue=int(excluded.sum()),unrestricted=compare(displayed,registered),
               excluded=compare(displayed[excluded],registered[excluded]))
    ids,native,old_a,old_p,arrival,priority,base,displayed,registered,raw,q=[
        a[shared]for a in [ids,native,old_a,old_p,arrival,priority,base,displayed,registered,raw,q]]
    positions=(ids[:,:,None]==native[:,None,:]).argmax(2)
    np.testing.assert_array_equal(take(native,positions),ids)
    x=np.where(ids>=0,take(arrival,positions),old_a)
    y=np.where(ids>=0,take(priority,positions),old_p)
    engine=restore(paths,q,ids)
    arms={}
    for key,enter,rank in [('archived',old_a,old_p),('entry_only',x,old_p),
                           ('utility_only',old_a,y),('both',x,y)]:
        arms[key]=engine(enter,rank)
    previous,u0,g0=arms['archived']
    combined,u1,g1=arms['both']
    np.testing.assert_array_equal(previous['compact'],base)
    stable=displayed[:,0]==registered[:,0]
    before=previous['selected']
    after=combined['selected']
    first_three=(before[:,:3]==after[:,:3]).all(1)
    changed=~stable
    suppressed=(base[:,0]==raw[:,0])&changed
    ready=(combined['compact'][:,0]==raw[:,0])
    # For the first three in placement order check two adjacent gaps, and
    # whether the opposed pairwise constraint creates a strict cycle.
    triangle=np.flatnonzero(R<3)
    np.testing.assert_array_equal(triangle,[0,1,9])
    y0=g0[:,triangle]
    y1=g1[:,triangle]
    cycle=lambda a:((a[:,0]>0)&(a[:,1]<0)&(a[:,2]>0))|((a[:,0]<0)&(a[:,1]>0)&(a[:,2]<0))
    conflict=cycle(y0)&cycle(y1)&first_three
    swapped=(np.argmin(abs(y0),axis=1)!=np.argmin(abs(y1),axis=1))
    def scope(z):
        groups={k:dict(changed=int((t[:,0]!=previous[k][:,0])[z].sum()),
                 accounting=int(((t[:,0]==registered[:,0])&changed)[z].sum()))
                for k,t in combined.items()}
        return dict(rows=int(z.sum()),differences=compare(displayed[z],registered[z]),
                    regenerated=compare(combined['compact'][z],raw[z]),
                    leader_changes=groups,
                    unguarded_only=int(((base[:,0]!=raw[:,0])&stable)[z].sum()),
                    guard_only=int(suppressed[z].sum()),
                    retained_placement_top3=int((first_three&changed)[z].sum()),
                    cycle=int((conflict&changed)[z].sum()),
                    weakest_margin_swapped=int((conflict&swapped&changed)[z].sum()),
                    matched_compact=int((ready&changed)[z].sum()),
                    intervention={key:{k:compare(previous[k][z],orders[k][z])for k in orders}
                                  for key,(orders,_,_) in arms.items()if key!='archived'})
    result=dict(same_slots=scope(retained['exact']),different_slots=scope(retained['reordered']),
                all_aligned=scope(np.ones(len(q),bool)))
    # Report numerical margins only as cohort summaries, with no identities.
    z=conflict&changed
    cycles=dict(count=int(z.sum()),even_if_entry_fixed=int(
        ((arms['utility_only'][0]['compact'][:,0]==raw[:,0])&z).sum()),
        even_if_priority_fixed=int(((arms['entry_only'][0]['compact'][:,0]==raw[:,0])&z).sum()),
        absolute_delta=summarize_values(abs(y0[z]-y1[z]).ravel()),
        weakest_separation=[summarize_values(np.diff(np.sort(abs(v[z]),axis=1)[:,:2],axis=1).ravel())
                            for v in [y0,y1]],
        mean_triangle=[v[z].astype('d').mean(0).tolist()for v in [y0,y1]] if z.any()else [])
    return dict(inputs=dict(receipt=receipt,decisions=doc['issued'],installed=ANCHOR,
                raw=MERIT,features=CHEMICAL,source=BANK,gate=LEARN,order=COST,
                review=REVIEW,memory=MEM),script=sha(__file__),dependencies=MODULES,
                labels=False,training=False,scope='technical only, historical review, identity-matched rows',
                counts=issue,groups=result,triangle=cycles)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--source',required=True)
    a.add_argument('--receipt',required=True)
    a.add_argument('--small',action='store_true')
    args=a.parse_args()
    root=Path(os.environ['XX'])
    place=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(place/'independent'),str(place/'fixed'),str(Path(os.environ['LAST'])/'source/src')]
    paths=dict(XVIII=Path(os.environ['XVIII'])/'inputs/fixed',
               XIX=Path(os.environ['XIX'])/'workstation/independent',
               merit=root/'workstation/admission/merit_A/registered.npz',
               chemistry=root/'diagnostics/native/leader_A/chemistry.npz',digest=CHEMICAL)
    out=root/'results/native'/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    out.mkdir(parents=True)
    need(not Path(args.source).is_absolute()and'..'not in Path(args.source).parts and
         args.source.split('/')[0]==('nFullF326'if args.small else'nFullF'),'Wrong diagnostic route')
    data=report(paths,root/'results/native'/args.source,args.receipt,args.small)
    durable(out/'summary.json',data)
    print('Leader movement',sha(out/'summary.json'),data['counts'])

