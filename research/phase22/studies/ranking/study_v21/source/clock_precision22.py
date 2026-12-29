"""Within-CPU frozen-score sensitivity to static receptor information on 2,117 targets.

Only inputs to already trained calendar networks change. Every receiver is
scored across the full axis before projection to a previously signed assay
address list. The matched refits are separate. Disrupted calibration and
distribution shift are admissible explanations for a decrease.
"""
from clock_neural22 import *
from clock_domain22 import assignment,FILES
import prospect_social22 as social
import prospect_model22 as direct
import prospect_joint22 as peers
import prospect_apply22 as decode
from types import SimpleNamespace as NS
import argparse, gc, time, os
import torch

BLOCKS=dict(sequence=((0,256),),pfam=((256,448),),interpro=((448,640),),
    function=((640,720),),domains=((256,640),),remaining=((0,256),(640,720)),entire=((0,720),))
def acquire_input(d,mode):
    cohort=social.readout('rkGraphA',d)
    before=social.unpack_annual(START,cohort,d)
    current=social.unpack_annual(FUTURE,cohort,d)
    t=torch.as_tensor
    base=NS(receptors=d.protein,groups={START:NS(annual=t(before.context,dtype=torch.float32))})
    info=assignment(base,d)
    width=80 if mode=='network'else 64
    # Independently verify that the first 64 unaugmented addresses
    # are exactly the original individual forecast packet.
    ind='rkFlowB';home,temp=folder(ind)
    source=home/'complete.json';protocol=json.loads(source.read_bytes())
    assert d.pin==protocol['control']
    note=home/(str(FUTURE)+'.json')
    assert sha(note)==protocol['packets'][str(FUTURE)]
    prior=json.loads(note.read_bytes())
    a=data(temp/(str(FUTURE)+'.npz'),prior['file'],['q','features','ids','context'])
    for key,v in a.items():assert digest(v)==prior['hashes'][key]
    EQ(a['ids'],current.ids[:,:64]);EQ(a['features'],current.features)
    EQ(a['context'],current.context);EQ(a['q'],current.q)
    shape=(len(d.q),width,112 if width==80 else 64)
    features=torch.zeros(shape,dtype=torch.float32)
    features[:,:64,:64]=t(current.features).half().float()
    if width==80:features[:,:,64:]=t(current.peers).half().float()
    packet=NS(annual=t(current.context,dtype=torch.float32),fingerprints=t(d.fp[current.q]),
           local=t(current.ids[:,:width],dtype=torch.long),features=features,n=len(d.q))
    return NS(bank=packet,plan=info,issued=cohort.digest,origin=sha(source),year=cohort.proof[str(FUTURE)])
def restore(d,source,mode):
    model=source.records[mode]
    root=folder(model['application'])[0]/mode
    path=root/'sealed.json';assert sha(path)==model['header']
    trained=json.loads(path.read_bytes());conditions=trained['conditions']
    module=peers if mode=='network'else direct
    z=torch.load(root/'network.pt',map_location='cpu',weights_only=True)
    engine=module.Forecast(**conditions['model']['net']).cpu()
    engine.load_state_dict(z['network'],strict=True)
    engine.eval();engine.requires_grad_(False)
    EQ(z['profile'].numpy(),d.protein)
    assert model['clock']==2023
    return engine
def array(matrix,plan,key,method):
    if method=='aligned':
        assert key=='base';return matrix
    which=dict(near=plan.order,repeat=plan.repeat,shuffle=plan.previous)[method]
    x=matrix.copy()
    for a,b in BLOCKS[key]:x[:,a:b]=matrix[which,a:b]
    return x
@torch.inference_mode()
def forecast(device,packet,receptors,requests):
    axis=device.targets(torch.as_tensor(receptors),packet.annual)
    order=np.empty((packet.n,10),'i2')
    likelihood=np.empty_like(order)
    full=torch.empty((packet.n,S,5),dtype=torch.float32)
    for begin in range(0,packet.n,448):
        subset=slice(begin,min(begin+448,packet.n))
        item=device(packet.fingerprints[subset],packet.local[subset],packet.features[subset],axis)
        assert torch.isfinite(item).all()
        full[subset]=item
        heads=decode.scores(item)
        order[subset]=decode.order(heads['combined'],10).numpy()
        likelihood[subset]=decode.order(heads['likelihood'],10).numpy()
    pin=digest(full.numpy())
    measured=full[requests.row,requests.col].numpy()
    return dict(order=order,likelihood=likelihood,measured=measured),pin
def project(d,source,mode,root):
    p=acquire_input(d,mode);model=restore(d,source,mode)
    shuffled=source.records['network_shuffle'if mode=='network'else'swap']
    assert p.plan.proof['prior']['order']==shuffled['colors']['order']
    log('plan',mode,p.plan.proof)
    refs=source.arrays[mode]
    sections={};outputs={};initial=None
    jobs=[('base','aligned'),('entire','near'),('entire','repeat'),('entire','shuffle')]
    jobs.extend((key,name)for name in ('near','shuffle')for key in BLOCKS if key!='entire')
    for name,option in jobs:
        start=time.monotonic()
        x=array(d.protein,p.plan,name,option)
        key=option if name=='base'else name+'_'+option
        payload,dense=forecast(model,p.bank,x,source)
        if initial is None:
            previous=refs.orders['combined']
            gap=np.abs(refs.assays-payload['measured'])
            match=dict(rows=int((previous!=payload['order']).any(1).sum()),
                positions=int((previous!=payload['order']).sum()),
                altered=int((np.sort(previous,1)!=np.sort(payload['order'],1)).any(1).sum()),
                max=float(gap.max()),q99=float(np.quantile(gap,.99)),mean=float(gap.mean()))
            log('replay',mode,match)
            # This is a new, within-CPU experiment. The previous GPU run is
            # a precision control only. Its preset 0.5% position criterion
            # remains visible even if CPU and accelerator disagree.
            match['within_prior_tolerance']=bool(match['positions']<len(previous)*.05
                    and match['max']<.18 and match['q99']<.025)
            assert match['max']<.18 and match['q99']<.025
            # Repeat the unchanged predictor on this CPU before accepting any
            # perturbation. A single change in its scored tensor terminates.
            clone,second=forecast(model,p.bank,x,source)
            for k,v in payload.items():EQ(v,clone[k])
            assert dense==second
            match['same_host_repeat']=second
            initial=payload
        path=root/(mode+'_'+key+'.npz')
        atomic(path,lambda f:np.savez_compressed(f,**payload))
        stamp=dict(forecasts={k:digest(v)for k,v in payload.items()},profile=digest(x),record=sha(path),
                   dense=dense,changed=int((x!=d.protein).any(1).sum()),rows=int((payload['order']!=initial['order']).any(1).sum()),
                   moved=int((payload['order']!=initial['order']).sum()),seconds=time.monotonic()-start)
        note=path.with_suffix('.json');record(note,stamp)
        sections[key]=dict(registration=sha(note),**stamp)
        outputs[key]=payload
        log('sealed',mode,key,round(stamp['seconds'],2),stamp['changed'],stamp['rows'])
    outputs['accelerator']=dict(order=refs.orders['combined'],likelihood=refs.orders['likelihood'],measured=refs.assays)
    return outputs,dict(model=source.records[mode],replay=match,assignments=p.plan.proof,receipts=sections,
                         individual=p.origin,context=p.issued,issuance=p.year)

def read(d,source,projected,threads,calendar):
    bank=evaluate_bank(d,FUTURE)
    i,t=np.nonzero(bank.labels)
    EQ(source.row,i);EQ(source.col,t)
    rows={};personal={};views={}
    for key,entry in projected.items():
        issued={k:score(bank,entry[k])for k in ('order','likelihood')}
        assert entry['measured'].shape==(len(i),5)
        _,pos,signed,dose,_=entry['measured'].astype('f8').T
        predicted={}
        # Fraction on observed opposing pairs and on the restricted top list
        # represent distinct estimands. Store both, retaining all mixed queries.
        detail={}
        for k,v in dict(sign=signed,blend=signed+.35*dose,active=pos).items():
            matrix=np.empty(bank.labels.shape,'f');matrix[i,t]=v
            precise,bounds=full_pairs(bank,{k:matrix})
            del matrix
            predicted[k]=precise[k];detail[k]=bounds[k]
        rows[key]=dict(orders={k:values(bank,v)for k,v in issued.items()},assay=detail)
        personal[key]=predicted;views[key]=issued
        log('score',calendar,key,round(rows[key]['orders']['order']['map10'],7),
              round(detail['sign']['macro'],7))
    pairs=[k+'__aligned'for k in views if k!='aligned']
    restricted={};measured={};bootstrap={}
    for item in pairs:
        a,b=item.split('__')
        restricted[item]={k:difference(bank,views[a][k],views[b][k],k=='order')for k in views[b]}
        strata={}
        for label,subset in [('all',bank.mixed)]+[(k,v&bank.mixed)for k,v in bank.strata.items()if k!='mixed']:
            strata[label]={k:group_paired(personal[a][k],personal[b][k],bank,subset)
                     for k in personal[b]}
        measured[item]=strata
    for k,scores in [('archive',{key:x['order'] for key,x in views.items()}),
            ('conditional',{key:dict(x['order'],choice=personal[key]['sign'])for key,x in views.items()})]:
        bootstrap[k]=draws(bank,bank.clusters['chemistry'],pairs,scores,min(threads,12),4096)
    return dict(table=rows,restricted=restricted,assay=measured,bootstrap=bootstrap)
def main():
    root,temp=folder(os.environ['UNIT'])
    root.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS'])
    torch.set_num_threads(min(threads,16))
    d=registered()
    raw=collect(d)
    projections={};runtime={}
    with threadpool_limits(limits=1,user_api='blas'):
        for mode in ('calendar','network'):
            projections[mode],runtime[mode]=project(d,raw,mode,root)
            gc.collect()
    assert runtime['calendar']['assignments']==runtime['network']['assignments']
    card=dict(previous_replay=sha(Path(__file__).with_name('clock_modality22.py')),architecture='fixed first-report networks, within-CPU',blocks=BLOCKS,input=d.pin,forecast=runtime,
           control=TRACES,software=torch.__version__,threads=torch.get_num_threads(),
           operation=sha(Path(__file__)),release=os.environ['REL'],job=os.environ['PBS_JOBID'])
    registration=seal(root/'registration.json.gz',card)
    log('registered',registration)
    torch.set_num_threads(1)
    out={}
    with threadpool_limits(limits=1,user_api='blas'):
        for mode,tables in projections.items():
            out[mode]=read(d,raw,tables,threads,mode)
    report=dict(runtime=card,proof=registration,grade=out)
    h=seal(root/'readout.json.gz',report)
    log('complete',h)
if __name__=='__main__':main()
