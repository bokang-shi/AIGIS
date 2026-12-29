"""Fit annual analogue-to-receptor transitions with withheld application controls."""
from prospect_load22 import *
from prospect_joint22 import Forecast,loss
from prospect_social22 import batch
import copy
def settings(name):
    preset=dict(seed=72825,epochs=12,batch=544,lr=.0015,last=END,assignment='aligned',
        net=dict(identity=True),power=.74,loss=[.22,.33,.63,.24,.68,.50,.022])
    branches=('network','private','rescue','fixed','rotate')
    for kind in branches:
        for held in ('','_held'):
            if name==kind+held:
                preset['net']['scope']=kind
                if held:preset['last']=END-1
                return NS(**preset,name=name)
    cases=dict(network_off=dict(assignment='none',net=dict(identity=True,bio=False)),
          network_shuffle=dict(assignment='shuffle'),network_flat=dict(net=dict(identity=True,depth=0)),
          network_notime=dict(net=dict(identity=True,history=False)),network_identity=dict(net=dict(identity=False)),
          network_nobits=dict(net=dict(identity=True,bits=False)),network_noaxis=dict(net=dict(identity=False,bits=False)),
          network_strict=dict(last=END-1,assignment='none',net=dict(identity=True,bio=False)),
          graph_dual=dict(seed=74319,epochs=16,batch=480,net=dict(dual=True,identity=True,d=176,width=512,depth=2,drop=.30),
               power=.84,loss=[.2,.35,.83,.30,.8,.9,.035]),
          graph_plus=dict(seed=73660,epochs=20,batch=384,net=dict(dual=True,identity=True,d=224,r=160,width=640,depth=3,drop=.30),
               power=.82,loss=[.16,.29,.77,.33,.90,.63,.046]),
          graph_weak=dict(seed=91976,epochs=17,batch=488,net=dict(dual=True,identity=True,d=176,width=512,depth=2,drop=.27),
               power=.97,loss=[.15,.31,1.10,.35,.61,.88,.17]),
          graph_self=dict(seed=74319,epochs=16,batch=480,net=dict(dual=True,identity=True,d=176,width=512,depth=2,drop=.30,scope='private'),
               power=.84,loss=[.2,.35,.83,.30,.8,.9,.035]))
    preset.update(cases[name])
    return NS(**preset,name=name)
def files():
    items=('prospect_load22.py','prospect_model22.py','prospect_social22.py','prospect_joint22.py',
         'prospect_operator22.py','prospect_forecast22.py','prospect_network22.py','prospect_exchange22.cpp',
         'prior_full22.py','tetrad_apply22.py','tetrad_net22.py','geo_net22.py','fragment_net22.py')
    return {v:sha(Path(__file__).with_name(v))for v in items}
def table(m,c,device):
    order=np.arange(S)
    if c.assignment=='shuffle':
        rng=np.random.default_rng(225571)
        # Estimate the assignment strata from historical evidence visible
        # before the first cohort used for learning.
        count=m.groups[START].annual[:,0].cpu().numpy()
        for chunk in np.array_split(np.argsort(count,kind='stable'),16):order[chunk]=rng.permutation(chunk)
    matrix=m.receptors[order].copy()
    if c.assignment=='none':matrix.fill(0.)
    assert c.assignment in ('aligned','shuffle','none')
    return torch.as_tensor(matrix,device=device),dict(source=digest(matrix),order=digest(order))
def train(m,c,device,home,temp):
    for path in (home,temp):path.mkdir(parents=True,exist_ok=True)
    checkpoint=temp/'resume.pt';state=temp/'resume.json';seal=home/'sealed.json'
    model=home/'network.pt'
    profile,bio=table(m,c,device)
    steps=len(timeline(m,c.seed,c.batch,c.last))
    protocol=dict(steps=steps,model=vars(c),inputs=m.protocol,receptors=bio,files=files(),
              objective='first-year outcomes only',choice='final epoch EMA')
    if seal.is_file():
        entry=json.loads(seal.read_bytes());assert entry['conditions']==protocol
        assert entry['weights']==sha(model)
        return sha(seal)
    torch.manual_seed(c.seed)
    net=Forecast(**c.net).to(device)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    params=list(net.parameters());averaged=list(ema.parameters())
    optimizer=torch.optim.AdamW(params,lr=c.lr,fused=True,weight_decay=.027)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=c.lr,total_steps=steps*c.epochs,
          pct_start=.095,div_factor=11.,final_div_factor=17.)
    trace=[];count=sum(p.numel()for p in params)
    if state.is_file():
        current=json.loads(state.read_bytes())
        assert current['protocol']==protocol and current['model']==sha(checkpoint)
        stored=torch.load(checkpoint,map_location='cpu',weights_only=True)
        net.load_state_dict(stored['state']);ema.load_state_dict(stored['ema'])
        optimizer.load_state_dict(stored['optimizer']);schedule.load_state_dict(stored['schedule'])
        trace=stored['trace'];torch.cuda.set_rng_state(stored['rng'])
        del stored
    log('begin',c.name,count,steps,c.epochs,len(trace))
    for epoch in range(len(trace)+1,c.epochs+1):
        net.train()
        running=torch.zeros(9,device=device)
        t=time.time()
        sequence=timeline(m,c.seed+epoch,c.batch,c.last)
        assert len(sequence)==steps
        for j,(year,rows)in enumerate(sequence):
            assert START<=year<=c.last and year<FUTURE
            z=m.groups[year]
            idx=torch.as_tensor(rows,dtype=torch.long,device=device)
            b=prepare_labels(z,rows,idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                w=net.targets(profile,z.annual)
                y=net(z.fingerprints[idx],z.local[idx],z.features[idx],w)
                objective,terms=loss(y,b,c.loss,c.power)
            objective.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,2.15)
            optimizer.step();schedule.step()
            update=(epoch-1)*steps+j+1
            with torch.no_grad():
                if update%3==0:torch._foreach_lerp_(averaged,params,min(1.,max(.037,3./update)))
                running+=torch.cat([objective.detach()[None],terms,norm[None]])
            if epoch==1 and j in (0,64,256):
                log('step',c.name,epoch,j,round(float(objective.detach()),5),round(time.time()-t,2),
                    torch.cuda.max_memory_allocated())
        summary=(running/steps).tolist();assert all(math.isfinite(v)for v in summary)
        duration=round(time.time()-t,2)
        trace.append(dict(epoch=epoch,elapsed=duration,means=summary))
        log('complete',c.name,epoch,duration,round(summary[0],5))
        if epoch<c.epochs and epoch%3==0:
            data=dict(state=net.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
                 schedule=schedule.state_dict(),trace=trace,rng=torch.cuda.get_rng_state())
            atomic(checkpoint,lambda f:torch.save(data,f))
            record(state,dict(protocol=protocol,model=sha(checkpoint),epoch=epoch))
    atomic(model,lambda f:torch.save(dict(network=ema.state_dict(),profile=profile),f))
    record(seal,dict(conditions=protocol,weights=sha(model),parameters=count,training=trace,
          peak=torch.cuda.max_memory_allocated(),hardware=torch.cuda.get_device_name(),version=str(torch.__version__),
          job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('fitted',c.name,sha(model),model.stat().st_size)
    return sha(seal)
def run():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('arms',nargs='+')
    args=p.parse_args()
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    device='cuda';assert torch.cuda.is_bf16_supported()
    d=registered();m=batch(args.source,d,device)
    home,temp=folder(os.environ['UNIT'])
    controls={};issued={}
    from prospect_forecast22 import apply
    for name in args.arms:
        torch.cuda.reset_peak_memory_stats()
        sha0=train(m,settings(name),device,home/name,temp/name)
        controls[name]=sha0
        gc.collect();torch.cuda.empty_cache()
        issued[name]=apply(m,device,home/name,sha0)
    record(home/'complete.json',dict(receipts=controls,outputs=issued,release=os.environ['REL'],
           source=args.source,study=sha(Path(__file__))))
if __name__=='__main__':run()
