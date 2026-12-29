"""Train matched activity and selectivity heads before opening scoring addresses."""
from tetrad_data22 import *
from tetrad_net22 import FourWay,loss
import argparse,copy
FILESET=('tetrad_fit22.py','tetrad_data22.py','tetrad_net22.py','themes22.py','thematic22.py',
         'fragment_net22.py','geo_net22.py','condense22.py')
def methods():
    deep=dict(d=288,r=160,latent=960,hypotheses=5,rate=.31)
    return dict(matched={},null=dict(intervention=[0.]*5),
          within=dict(intervention=[.84,0.,0.,0.,0.]),
          off=dict(bio='off'),reassigned=dict(bio='reassigned'),
          hard=dict(cliff=True),repeat=dict(seed=503959),
          repeat_off=dict(bio='off',seed=503959),hard_off=dict(cliff=True,bio='off'),
          contact=dict(net=deep,cliff=True,epochs=37,batch=672,rate=.00125,seed=502212),
          inversion=dict(intervention=[.12,.98,.65,.20,.12],base=[.29,.40,.26,.80,.45,.39],power=.58,
                epochs=30,seed=502513),
          zero=dict(net=dict(identity=False)))
def options(name):
    z=dict(name=name,seed=503987,epochs=26,batch=832,extra=136,rate=.00170,power=.72,
          base=[.34,.45,.28,.71,.35,.25],intervention=[.19,.34,.23,.08,.08],net={},bio='aligned',cliff=False)
    z.update(methods()[name]);return NS(**z)
def biology(b,c,device):
    permutation=np.arange(S)
    if c.bio=='reassigned':
        rng=np.random.default_rng(55791)
        for group in np.array_split(np.argsort(b.density,kind='stable'),24):permutation[group]=rng.permutation(group)
    x=b.clinical[permutation].copy()
    if c.bio=='off':x.fill(0.)
    assert np.isfinite(x).all()
    return torch.as_tensor(x,dtype=torch.float32,device=device),dict(content=digest(x),rows=digest(permutation))
def fit(b,c,device,dest,scratch):
    dest.mkdir(parents=True,exist_ok=True);scratch.mkdir(parents=True,exist_ok=True)
    done=dest/'sealed.json';temporary=scratch/'resume.pt';status=scratch/'resume.json'
    profile,assignment=biology(b,c,device)
    protocol=dict(fit=vars(c),inputs=b.trace,receptors=assignment,
                  scripts={k:sha(Path(__file__).with_name(k))for k in FILESET})
    if done.exists():
        record0=json.loads(done.read_bytes());assert record0['protocol']==protocol
        assert sha(dest/'best.pt')==record0['model']
        return sha(done)
    torch.manual_seed(c.seed)
    model=FourWay(b.prior.clone(),**c.net).to(device)
    avg=copy.deepcopy(model).eval().requires_grad_(False)
    params=list(model.parameters());shadow=list(avg.parameters())
    opt=torch.optim.AdamW(params,lr=c.rate,weight_decay=.026,fused=True)
    steps=math.ceil(b.m/c.batch)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,c.rate,total_steps=steps*c.epochs,pct_start=.092,div_factor=8.,final_div_factor=22.)
    history=[]
    if status.exists():
        keep=json.loads(status.read_bytes())
        assert keep['protocol']==protocol and sha(temporary)==keep['file']
        init=torch.load(temporary,map_location='cpu',weights_only=True)
        model.load_state_dict(init['state']);avg.load_state_dict(init['mean'])
        opt.load_state_dict(init['optimizer']);plan.load_state_dict(init['plan'])
        torch.cuda.set_rng_state(init['rng']);history=init['epochs']
        del init
    count=sum(p.numel()for p in params)
    log('training',c.name,steps,c.epochs,count,len(history))
    for epoch in range(len(history)+1,c.epochs+1):
        begin=time.time()
        rng=np.random.default_rng(c.seed+epoch)
        schedule=rng.permutation(b.m)
        totals=torch.zeros(13,device=device)
        model.train()
        for j in range(steps):
            ids=schedule[j*c.batch:(j+1)*c.batch]
            ordinary=observations(b,ids,device)
            pair,contra=select(b,rng,c.extra,c.cliff)
            loc=torch.as_tensor(np.concatenate([ids,pair]),device=device,dtype=torch.long)
            twin=torch.as_tensor(contra,device=device,dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=model(b.fp.index_select(0,loc),profile)
                error,components=loss(y,ordinary,twin,c.base+c.intervention,c.power)
            error.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,2.0)
            opt.step();plan.step()
            tick=(epoch-1)*steps+j+1
            with torch.no_grad():
                totals+=torch.cat([error.detach()[None],components,norm[None]])
                if tick%3==0:torch._foreach_lerp_(shadow,params,min(1.,max(.028,3./tick)))
            if epoch==1 and j in (0,96):log(c.name,'step',j,float(error.detach()),torch.cuda.max_memory_allocated())
        summary=(totals/steps).cpu().tolist()
        if not all(math.isfinite(v)for v in summary):raise ValueError('nonfinite means')
        dt=round(time.time()-begin,3)
        history.append(dict(epoch=epoch,seconds=dt,terms=summary))
        log(c.name,epoch,dt,round(summary[0],5))
        if epoch<c.epochs and epoch%5==0:
            state=dict(state=model.state_dict(),mean=avg.state_dict(),optimizer=opt.state_dict(),plan=plan.state_dict(),
                    rng=torch.cuda.get_rng_state(),epochs=history)
            atomic(temporary,lambda f:torch.save(state,f))
            record(status,dict(file=sha(temporary),protocol=protocol,count=epoch))
    # The final EMA is sealed for every arm. No receiver label or scoring
    # address is needed for checkpoint selection or early stopping.
    target=dest/'best.pt'
    atomic(target,lambda f:torch.save(dict(model=avg.state_dict(),receptors=profile),f))
    record(done,dict(protocol=protocol,history=history,model=sha(target),policy='final EMA',
          parameters=count,device=torch.cuda.get_device_name(),torch=torch.__version__,
          peak=torch.cuda.max_memory_allocated(),job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('sealed',c.name,sha(done),target.stat().st_size)
    return sha(done)
def go():
    arg=argparse.ArgumentParser();arg.add_argument('arms',nargs='+',choices=list(methods()))
    a=arg.parse_args()
    torch.set_num_threads(min(4,int(os.environ.get('THREADS','4'))))
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    device='cuda';assert torch.cuda.is_bf16_supported()
    name=os.environ['UNIT']
    base=Path(os.environ['XXII'])/'results/ranking/tetrad'/name
    scratch=Path(os.environ['SCR'])/'ranking/tetrad'/name
    home=Path(os.environ['XVIII'])/'inputs/fixed'
    bank=Path(os.environ['WORK'])/'phase17/input/measured.npy'
    ref=Path(os.environ['XX'])/'results/admission/changes_A/ranked/orders.npz'
    b=assemble(home,ref,bank,device,any(options(k).cliff for k in a.arms))
    receipts={}
    for k in a.arms:
        torch.cuda.reset_peak_memory_stats()
        receipts[k]=fit(b,options(k),device,base/k,scratch/k)
        gc.collect();torch.cuda.empty_cache()
    record(base/'training.json',dict(arms=a.arms,seals=receipts))
    from tetrad_apply22 import evaluate
    evaluate(b,base,receipts,device)
if __name__=='__main__':go()
