"""CX3 matched chemical, biological and pharmacological cross-attention refits."""
from contact22 import *
from condense22 import ORD
from thematic22 import atomic,record
import argparse,copy
def specs():
    return dict(aligned={},none=dict(bio='none'),shuffled=dict(bio='shuffle'),
        no_esm=dict(bio='no_esm'),no_domains=dict(bio='no_domains'),
        no_polarity=dict(weights=[.4,.55,0.,.24,.16,0.,0.,0.,.007]),
        no_attention=dict(net=dict(cross=False)),
        biological=dict(net=dict(identities=False),lr=.00115),
        discovered=dict(seed=28917,net=dict(width=320,heads=8,depth=5,protein_depth=3,dimensions=144,
             drop=.30,hypotheses=4),hard=14,epochs=32,batch=768,lr=.00115,
             weights=[.46,.58,.78,.25,.12,.8,.85,.55,.006]))
def config(name):
    basic=dict(name=name,bio='aligned',seed=28841,epochs=24,batch=1024,hard=8,lr=.0016,
            weights=[.4,.55,.65,.24,.16,.45,.5,.32,.007],net={})
    basic.update(specs()[name])
    return NS(**basic)
def background(d,bio):
    order=np.arange(S)
    if bio=='shuffle':
        rng=np.random.default_rng(833041)
        for part in np.array_split(np.argsort(d.prior),22):order[part]=rng.permutation(part)
    p=d.protein[order].copy()
    if bio=='none':p.fill(0.)
    elif bio=='no_esm':p[:,:256]=0.
    elif bio=='no_domains':p[:,256:640]=0.
    else:assert bio in ('aligned','shuffle')
    return torch.as_tensor(p,dtype=torch.float32,device=d.x.device),digest(order),digest(p)
def offers(d,p):
    z=data(p,ORD,['q','eligible','related__late','incoming','earlier__raw_utility',
          'earlier__raw_rank','earlier__raw_sign'])
    q=z['q'];axis=z['eligible']
    np.testing.assert_array_equal(axis,d.valid)
    assert len(q)==18323 and 15874 not in q and len(np.unique(q))==len(q)
    target=np.column_stack([z[k]for k in ('related__late','incoming','earlier__raw_utility',
                   'earlier__raw_rank','earlier__raw_sign')])
    index=np.searchsorted(axis,target)
    np.testing.assert_array_equal(axis[index],target)
    return q,torch.as_tensor(index,device=d.x.device,dtype=torch.long)
@torch.inference_mode()
def report_scores(net,d,profile,query,reference,chunk=24):
    net.eval()
    idx=torch.as_tensor(query,device=d.query.device,dtype=torch.long)
    columns=torch.arange(S,device=d.query.device)[None].expand(chunk,-1)
    fields=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        bank=net.targets(profile)
        for i in range(0,len(idx),chunk):
            q=idx[i:i+chunk];n=len(q)
            chem=net.chemicals(d.query[q]);rough=net.rough(chem,bank)
            pred=rough+net.condition(chem,bank,columns[:n])
            r,a,c,b=pred.unbind(2)
            weighted=.5*(r.sigmoid()*c.sigmoid()+a.sigmoid())
            chosen=torch.cat([reference[i:i+chunk],torch.topk(weighted,28,1).indices,
                   torch.topk(a,12,1).indices,torch.topk(rough[:,:,1],12,1).indices],1)
            out=pred[torch.arange(n,device=d.query.device)[:,None],chosen]
            assert out.isfinite().all()
            fields.append((chosen.short().cpu(),out.half().cpu()))
    y,u=[torch.cat(v).numpy()for v in zip(*fields)]
    return dict(q=query,ids=d.valid[y],scores=u)
def train(d,c,path,reference):
    path.mkdir(exist_ok=True,parents=True);done=path/'complete.json'
    spec=vars(c);device=d.x.device
    signature=dict(cfg=spec,packet=d.metadata,selectors=ORD,release=os.environ['REL'],
        programs={k:sha(Path(__file__).with_name(k))for k in ['contact_fit22.py','contact22.py',
               'themes22.py','thematic22.py','condense22.py']})
    if done.exists():
        z=json.loads(done.read_text());assert z['signature']==signature
        for name,pin in z['files'].items():assert sha(path/name)==pin
        return
    begin=time.time()
    torch.manual_seed(c.seed)
    net=Interaction(d.baseline.clone(),**c.net).to(device)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    proteins,indices,source=background(d,c.bio)
    opt=torch.optim.AdamW(net.parameters(),lr=c.lr,fused=True,weight_decay=.028)
    total=math.ceil(d.n/c.batch)*c.epochs
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,c.lr,total_steps=total,pct_start=.08,div_factor=8.,final_div_factor=20.)
    live=list(net.parameters());shadow=list(avg.parameters());it=0
    run=dict(signature=signature,params=sum(p.numel()for p in live),card=torch.cuda.get_device_name(),
        torch=torch.__version__,inputs=source,assignment=indices,files={},trace=[])
    log('start',c.name,'parameters',run['params'],'steps',total)
    for epoch in range(1,c.epochs+1):
        net.train()
        progress=[]
        order=torch.randperm(d.n,device=device)
        for q in order.split(c.batch):
            it+=1
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                objective,parts=loss(net,d,proteins,q,c)
            objective.backward()
            norm=torch.nn.utils.clip_grad_norm_(live,2.5)
            opt.step();plan.step()
            with torch.no_grad():
                if it%4==0:torch._foreach_lerp_(shadow,live,max(.028,4./it))
                progress.append(torch.cat([objective[None],parts,norm[None]]).detach())
        summary=torch.stack(progress).mean(0).cpu().tolist()
        assert np.isfinite(summary).all()
        if epoch in (4,12,c.epochs):
            predictions=report_scores(avg,d,proteins,*reference,chunk=16 if c.name=='discovered'else 24)
            f=path/f'e{epoch}.npz';atomic(f,lambda u:np.savez_compressed(u,**predictions))
            run['files'][f.name]=sha(f)
            checkpoint=dict(cfg=spec,epoch=epoch,state=avg.state_dict(),prior=d.baseline,protein=proteins,
                            axis=torch.as_tensor(d.valid,dtype=torch.long),signature=signature)
            f=path/f'e{epoch}.pt';atomic(f,lambda u:torch.save(checkpoint,u))
            run['files'][f.name]=sha(f)
            del checkpoint,predictions
        elapsed=round(time.time()-begin,1)
        msg=dict(epoch=epoch,history=summary,wall=elapsed,peak=int(torch.cuda.max_memory_allocated()))
        run['trace'].append(msg)
        record(path/'progress.json',run)
        log(c.name,'epoch',epoch,'seconds',elapsed,'loss',round(summary[0],5),'peak',round(msg['peak']/1.e9,2))
    record(done,run)
def main():
    p=argparse.ArgumentParser();p.add_argument('identity');p.add_argument('methods',nargs='+',choices=list(specs()))
    args=p.parse_args()
    blocked=[int(key)for key in args.identity.split('_')]
    torch.set_num_threads(min(4,int(os.environ['THREADS'])));torch.set_float32_matmul_precision('high')
    root=Path(os.environ['XVIII'])/'inputs/fixed'
    work=Path(os.environ['WORK'])/'phase17/input/measured.npy'
    d=corpus(root,work,blocked,'cuda')
    log('corpus',d.metadata)
    official=Path(os.environ['XX'])/'results/admission/changes_A/ranked/orders.npz'
    reference=offers(d,official)
    dest=Path(os.environ['XXII'])/'results/ranking/contact'/os.environ['UNIT']
    for name in args.methods:
        torch.cuda.reset_peak_memory_stats()
        train(d,config(name),dest/name,reference)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
