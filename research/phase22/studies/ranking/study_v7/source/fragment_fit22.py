"""Fit graph and descriptor models on historical interactions, then seal forecasts.

A representative may be scored for a pre-registered nonoverlapping donor
fold, or for all guarded later queries. Slates are a compact probe set only,
never model inputs. Each graph independently issues complete-axis top 32s.
"""
import copy,argparse,psutil
from fragment_data22 import *
from fragment_net22 import *
RESULT=OUT/'fragments'
def arms():
    return dict(enter={},chemical_only=dict(biology='off'),permuted=dict(biology='permuted'),
        background=dict(biology='control'),no_local=dict(biology='no_location'),
        no_graph=dict(net=dict(graph=False)),no_bitset=dict(net=dict(use_fp=False,m=512)),
        message_only=dict(net=dict(use_fp=False,erg=False,h=160,m=512,steps=5),seed=610223,lr=.00155),
        physical=dict(net=dict(learned=False,steps=5),seed=610257,lr=.00155),
        no_sign=dict(weights=[.38,.5,0.,0.,.3,0.]),
        rare=dict(seed=610281,lr=.00135,epochs=25,net=dict(m=768,size=192,h=160,steps=5,depth=3),
                   weights=[.28,.51,.7,.42,.35,.32],power=.58))
def recipe(name):
    settings=dict(name=name,seed=610207,batch=704,epochs=19,net={},lr=.0019,power=.72,biology='full',
        weights=[.38,.5,.55,.28,.3,.2])
    settings.update(arms()[name])
    return NS(**settings)
def code():
    return {k:sha(HERE/k)for k in ['fragment_data22.py','fragment_net22.py','fragment_fit22.py',
        'ligand_graph22.py','surface22.py','proof22.py','exposure22.py','vault.py']}
def biological_inputs(m,c):
    policy=c.biology
    r=m.r
    identity=np.arange(S)
    if policy=='permuted':
        rng=np.random.default_rng(617501)
        for group in np.array_split(np.argsort(r.count,kind='stable'),26):identity[group]=rng.permutation(group)
    fields=['metadata','sequence','domain','control'if policy=='control'else 'regional']
    if policy=='off':fields=[None]*4
    if policy=='no_location':fields[-1]=None
    table=[m.profile[x][identity] if x else None for x in fields]
    return table,dict(identity=sig(identity),keys=fields,values=[sig(v.cpu().numpy())if v is not None else None for v in table])
def pause():
    if (RESULT/'pause').is_file()or psutil.virtual_memory().available<1.8*Gi:return True
    # Public workers can pause at a batch boundary using the pause marker.
    return False
def positions(heads):
    z,p0,c,level=heads.unbind(2)
    a,b=z.sigmoid(),p0.sigmoid();s=c.sigmoid()
    direct=.5*(b+a*s)
    balanced=a*torch.sigmoid(.65*c+.55*level)
    return dict(positive=b,measured=a,combined=direct,selective=balanced)
@torch.inference_mode()
def forecast(model,m,table,c):
    model.eval()
    tests=m.r.test
    if m.r.split is not None:
        raise NotImplementedError('the scored packet only covers the original guarded benchmark')
    assert np.array_equal(tests-m.data.n,m.data.q)
    outputs=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        receptors=model.protein(table)
        for j,ids in enumerate(chunked(tests,c.batch)):
            b=m.block(ids,False)
            logits=model.project(model.encode(b),receptors)
            assert logits.isfinite().all()
            tasks=positions(logits)
            menu=torch.stack([torch.argsort(value,dim=1,descending=True,stable=True)[:,:32]for value in tasks.values()],1)
            proposals=m.data.nominees[j*c.batch:j*c.batch+len(ids)]
            regular=torch.as_tensor(proposals,device=m.device).clamp(max=S-1)
            extras=menu[:,2,:24]
            probes=torch.cat([regular,extras],1)
            scores=logits[torch.arange(len(ids),device=m.device)[:,None],probes]
            outputs.append((menu.short().cpu().numpy(),scores.half().cpu().numpy()))
    indices,values=[np.concatenate(a)for a in zip(*outputs)]
    return dict(q=m.data.q,eligible=m.data.eligible,ids=m.data.eligible[indices],heads=np.array(list(tasks)),scores=values)
def save(model,p,protocol,epoch,stats,m,table,c):
    if p.with_suffix('.json').exists():
        card=file(p.with_suffix('.json'))
        assert card['protocol']==protocol and card['epoch']==epoch
        for name,h in card['files'].items():check(p.parent/name,h)
        return
    packet=forecast(model,m,table,c)
    weights=p.with_suffix('.pt')
    record=dict(weights=model.state_dict(),features=[torch.from_numpy(a)for a in m.scale],epoch=epoch,net=c.net)
    atomic(weights,lambda f:torch.save(record,f))
    payload=p.with_suffix('.npz');npz(payload,**packet)
    report(p.with_suffix('.json'),dict(protocol=protocol,epoch=epoch,history=stats,
            files={weights.name:sha(weights),payload.name:sha(payload)},issued=sig(packet['ids']),
            device=torch.cuda.get_device_name(),torch=torch.__version__,memory_bytes=torch.cuda.max_memory_allocated()))
    log('sealed',c.name,epoch,payload.stat().st_size,weights.stat().st_size)
def running_checkpoint(path,model,ema,opt,plan,record,setup):
    state=dict(weights=model.state_dict(),average=ema.state_dict(),optimizer=opt.state_dict(),plan=plan.state_dict(),
          schedule=record,protocol=setup,random=torch.get_rng_state(),gpu=torch.cuda.get_rng_state())
    atomic(path,lambda f:torch.save(state,f))
    report(path.with_suffix('.json'),dict(sha=sha(path),setup=setup,epochs=record['epoch'],step=record['step']))
def train(m,c):
    r=m.r;path=RESULT/c.name
    table,pin=biological_inputs(m,c)
    plan0=dict(scripts=code(),axis=m.data.inventory,interactions=EPISODES,profile=PROFILE,screen=sha(OUT/'identity/eligibility.json'),
               role=r.receipt,targets=sig(m.data.eligible),history=WIDE,fingerprint=LIGAND,fields=pin,method=vars(c),probe=FUSION)
    done=path/f'e{c.epochs}.json'
    if done.exists():
        card=file(done)
        assert card['protocol']==plan0
        for k,h in card['files'].items():check(path/k,h)
        return True
    torch.manual_seed(c.seed)
    torch.cuda.reset_peak_memory_stats()
    model=Directed(torch.as_tensor(r.prior,device=m.device),**c.net).to(m.device)
    average=copy.deepcopy(model).requires_grad_(False).eval()
    settings=dict(lr=c.lr,weight_decay=.037,fused=True)
    opt=torch.optim.AdamW(model.parameters(),**settings)
    size=math.ceil(len(r.fit)/c.batch)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,c.lr,total_steps=c.epochs*size,pct_start=.115,
            div_factor=7.,final_div_factor=14.)
    pending=path/'interrupted.pt'
    marker=pending.with_suffix('.json')
    state=dict(epoch=1,step=0,history=[],elapsed=0.,total=[0.]*8)
    if marker.exists():
        doc=file(marker);assert doc['setup']==plan0 and sha(pending)==doc['sha']
        record=torch.load(pending,map_location='cpu',weights_only=True)
        assert record['protocol']==plan0
        model.load_state_dict(record['weights']);average.load_state_dict(record['average'])
        opt.load_state_dict(record['optimizer']);plan.load_state_dict(record['plan'])
        torch.set_rng_state(record['random']);torch.cuda.set_rng_state(record['gpu'])
        state=record['schedule']
        del record
        log('resumed',c.name,state['epoch'],state['step'])
    parameters=list(model.parameters());shadow=list(average.parameters())
    log('model',c.name,len(r.fit),sum(p.numel()for p in parameters),size)
    for epoch in range(state['epoch'],c.epochs+1):
        rng=np.random.default_rng(c.seed+epoch)
        model.train()
        aggregate=torch.tensor(state['total'],device=m.device)
        start=time.perf_counter()
        for step,ids in enumerate(chunked(r.fit,c.batch,rng)):
            if step<state['step']:continue
            if step%72==0 and pause():
                state.update(epoch=epoch,step=step,total=aggregate.tolist(),elapsed=state['elapsed']+time.perf_counter()-start)
                running_checkpoint(pending,model,average,opt,plan,state,plan0)
                log('suspended',c.name,epoch,step)
                return False
            batch=m.block(ids,True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                answer=model(batch,table)
                value,terms=objective(answer,batch,model.endpoint,power=c.power,weights=c.weights)
            value.backward()
            norm=torch.nn.utils.clip_grad_norm_(parameters,2.0)
            opt.step();plan.step()
            update=(epoch-1)*size+step+1
            with torch.no_grad():
                if update%3==0:torch._foreach_lerp_(shadow,parameters,min(1.,max(.035,3./update)))
                aggregate.add_(torch.cat((value.detach()[None],terms,norm[None])))
            if epoch==1 and step in (0,48,256):
                log('step',c.name,step,float(value.detach()),torch.cuda.max_memory_allocated(),round(time.perf_counter()-start,2))
        means=(aggregate/size).tolist()
        assert all(math.isfinite(v)for v in means)
        seconds=round(state['elapsed']+time.perf_counter()-start,3)
        state['history'].append(dict(epoch=epoch,seconds=seconds,terms=means))
        log('trained',c.name,epoch,round(means[0],5),seconds)
        if epoch in {5,12,c.epochs}:
            save(average,path/f'e{epoch}',plan0,epoch,state['history'],m,table,c)
        state.update(epoch=epoch+1,step=0,total=[0.]*8,elapsed=0.)
    return True
def run():
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=list(arms()))
    a=p.parse_args()
    if pause():return
    guard()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if torch.cuda.mem_get_info()[0]<9*Gi:raise RuntimeError('insufficient graphics-memory headroom')
    data=core();readers=Material(data);readers.prepare();log('loaded',data.inventory,torch.cuda.memory_allocated())
    for name in a.names:
        if pause()or not train(readers,recipe(name)):break
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run()
