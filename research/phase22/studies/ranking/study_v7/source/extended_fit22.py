"""Train and seal additional historical-source development retrieval models."""
import argparse,copy,gc,math
from extended_material22 import *
from extended_net22 import Report,objective,virtual
from fragment_fit22 import pause
BOX=OUT/'retrospective'
def arms():
    return dict(common={},chemical=dict(assignment='off',net=dict(structured=False)),
      reassigned=dict(assignment='reassigned'),
      paired=dict(net=dict(bits=True),seed=54072,lr=.00155),
      core=dict(policy='core'),plus_w=dict(policy='plus_w'),
      no_unsigned=dict(weights=[.34,.51,.60,.26,.30,.21,0.]),
      location=dict(assignment='location'),
      transfer=dict(scope='series'),
      conditional=dict(weights=[.26,.4,.85,.42,.29,.48,.20],priority=1,epochs=23,
              seed=129451,power=.62,net=dict(d=224,h=160,r=176,depth=5,width=768),lr=.00145),
      split=dict(net=dict(decompose=False)))
def settings(name):
    cfg=dict(name=name,policy='all',scope='disjoint',assignment='full',epochs=19,lr=.00180,
         weights=[.34,.51,.60,.26,.30,.21,.26],priority=0,seed=54091,net={},batch=736,power=.72)
    cfg.update(arms()[name])
    return NS(**cfg)
def provenance():
    src=('extended_identity22.py extended_cut22.py extended_labels22.py extended_graph22.py '
       'extended_material22.py extended_net22.py extended_fit22.py fragment_net22.py '
       'fragment_data22.py fragment_fit22.py geo_net22.py themes22.py ligand_graph22.py surface22.py '
       'exposure22.py identify22.py proof22.py vault.py')
    return {k:sha(HERE/k)for k in src.split()}
def evidence(m,c):
    sources=['metadata','sequence','domain','regional']
    if c.assignment=='location':sources[-1]='control'
    index=np.arange(S)
    if c.assignment=='reassigned':
        rng=np.random.default_rng(739105)
        for z in np.array_split(np.argsort(m.r.counts,kind='stable'),24):index[z]=rng.permutation(z)
    else:assert c.assignment in ('off','full','location')
    table=[m.profile[k][index]for k in sources]
    if c.assignment=='off':table=[torch.zeros_like(u)for u in table]
    return table,dict(views=sources,assignment=sig(index),values=[sig(u.cpu().numpy())for u in table])
@torch.inference_mode()
def dispatch(m,c,net,features,probes):
    net.eval();records=[];top_scores=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        table=net.receptors(features)
        for j,rows in enumerate(fragment.chunked(m.r.probe,c.batch)):
            b=m.block(rows,False)
            result=net.project(net.chemistry(b),table)
            assert result.isfinite().all()
            levels=virtual(result)
            if c.policy=='core':levels={'cp':levels['cp']}
            if c.policy=='plus_w':levels.pop('discovery',None)
            if c.name=='no_unsigned':levels.pop('discovery',None)
            key=torch.stack(list(levels.values()),dim=1)
            # Stable sort fixes target-axis tie order.
            menu=key.argsort(dim=2,descending=True,stable=True)[:,:,:32]
            records.append(menu.short().cpu().numpy())
            if probes:
                proposed=m.data.nominees[j*c.batch:j*c.batch+len(rows)]
                idx=torch.as_tensor(proposed,device=m.device).long().clamp(max=S-1)
                idx=torch.cat([idx,menu[:,list(levels).index('cp'if c.policy=='core'else'combined'),:24]],1)
                values=result[torch.arange(len(rows),device=m.device)[:,None],idx]
                top_scores.append(values.half().cpu().numpy())
    entries=np.concatenate(records)
    results=dict(q=m.data.q,eligible=m.data.eligible,ids=m.data.eligible[entries],heads=np.array(list(levels)))
    if probes:
        raw=np.concatenate(top_scores)
        assert np.isfinite(raw).all()
        results['logits']=raw
    return results
def save(m,c,avg,features,config,folder,epoch,history):
    card=folder/f'e{epoch}.json'
    if card.exists():
        d=file(card);assert d['protocol']==config and d['epoch']==epoch
        for k,h in d['files'].items():check(folder/k,h)
        return
    final=epoch==c.epochs
    x=dispatch(m,c,avg,features,final)
    path=card.with_suffix('.npz');npz(path,**x)
    hashes={path.name:sha(path)}
    if final:
        p=card.with_suffix('.pt')
        packet=dict(model=avg.state_dict(),net=c.net,normalizer=[torch.from_numpy(z)for z in m.scale])
        atomic(p,lambda f:torch.save(packet,f));hashes[p.name]=sha(p)
    report(card,dict(protocol=config,history=history,epoch=epoch,files=hashes,menu=sig(x['ids']),
           torch=torch.__version__,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
    log('issued',c.name,epoch,path.stat().st_size)
def train(m,c):
    m.prepare(c.scope,c.policy)
    folder=BOX/c.name;folder.mkdir(parents=True,exist_ok=True)
    table,trace=evidence(m,c)
    cfg=dict(scripts=provenance(),input=m.r.receipt,prior=trace,history=PINS,
       primary=fragment.EPISODES,screen=fragment.FUSION,target_axis=sig(m.data.eligible),
       fingerprints=[fragment.LIGAND,BROAD_FP]if c.net.get('bits')else[],method=vars(c))
    if (folder/f'e{c.epochs}.json').exists():
        d=file(folder/f'e{c.epochs}.json')
        assert d['protocol']==cfg
        for k,h in d['files'].items():check(folder/k,h)
        return True
    torch.manual_seed(c.seed)
    net=Report(torch.as_tensor(m.r.prior,device=m.device),**c.net).to(m.device)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    params=list(net.parameters());target=list(avg.parameters())
    torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW(params,lr=c.lr,fused=True,weight_decay=.032)
    steps=math.ceil(len(m.r.fit)/c.batch)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,c.lr,total_steps=steps*c.epochs,pct_start=.095,
                div_factor=8.,final_div_factor=15.)
    marker=folder/'resume.json';state=folder/'resume.pt'
    rec=dict(epoch=1,next_step=0,history=[],total=[0.]*9,elapsed=0.)
    if marker.exists():
        d=file(marker);assert d['protocol']==cfg and d['file']==sha(state)
        obj=torch.load(state,map_location='cpu',weights_only=True)
        net.load_state_dict(obj['model']);avg.load_state_dict(obj['avg'])
        opt.load_state_dict(obj['optimizer']);plan.load_state_dict(obj['plan'])
        torch.cuda.set_rng_state(obj['cuda']);torch.set_rng_state(obj['cpu'])
        rec=obj['progress'];del obj
        log('resume',c.name,rec['epoch'],rec['next_step'])
    log('start',c.name,'records',m.r.receipt['records'],'steps',steps,'parameters',sum(x.numel()for x in params))
    for epoch in range(rec['epoch'],c.epochs+1):
        meter=torch.tensor(rec['total'],device=m.device)
        tick=time.monotonic()
        rng=np.random.default_rng(epoch+c.seed)
        for j,ids in enumerate(fragment.chunked(m.r.fit,c.batch,rng)):
            if j<rec['next_step']:continue
            if j%70==0 and pause():
                rec.update(epoch=epoch,next_step=j,total=meter.tolist(),elapsed=rec['elapsed']+time.monotonic()-tick)
                obj=dict(model=net.state_dict(),avg=avg.state_dict(),optimizer=opt.state_dict(),plan=plan.state_dict(),
                       cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),progress=rec)
                atomic(state,lambda f:torch.save(obj,f))
                report(marker,dict(protocol=cfg,file=sha(state)))
                log('suspended',c.name,epoch,j);return False
            b=m.block(ids,True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(b,table)
                loss,terms=objective(pred,b,net.shift,power=c.power,weights=c.weights,depth=c.priority)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,2.)
            opt.step();plan.step()
            update=(epoch-1)*steps+j+1
            with torch.no_grad():
                meter+=torch.cat([loss.detach()[None],terms,norm[None]])
                if update%3==0:torch._foreach_lerp_(target,params,min(1.,max(.033,3./update)))
            if epoch==1 and j in (0,64,512):
                log('step',c.name,j,float(loss.detach()),torch.cuda.max_memory_allocated(),round(time.monotonic()-tick,2))
        values=(meter/steps).tolist()
        assert all(math.isfinite(v)for v in values)
        duration=round(rec['elapsed']+time.monotonic()-tick,3)
        rec['history'].append(dict(epoch=epoch,seconds=duration,terms=values))
        log('trained',c.name,epoch,round(values[0],6),duration)
        if epoch in (5,12,c.epochs):save(m,c,avg,table,cfg,folder,epoch,rec['history'])
        rec.update(epoch=epoch+1,next_step=0,total=[0.]*9,elapsed=0.)
    return True
def run(names):
    if pause():return
    guard();torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if torch.cuda.mem_get_info()[0]<9*Gi:raise RuntimeError('insufficient free graphics memory')
    d=prepared()
    m=Repository(d,fingerprints=any(settings(k).net.get('bits',False)for k in names))
    log('loaded',d.inventory,d.extra_pin,torch.cuda.memory_allocated())
    for name in names:
        if pause()or not train(m,settings(name)):return
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=list(arms()))
    run(p.parse_args().names)
