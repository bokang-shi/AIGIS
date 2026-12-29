"""Matched-activity contrasts with assay and historical-identity controls."""
from opposition22 import *
import copy
def specifications():
 return dict(full={},aligned=dict(prior=.7,dose=1.5),swapped=dict(bio='swapped'),id_only=dict(bio='none'),
       strict=dict(seed=80341,dose=4.,prior=.45,sign=.15,potency=.85,epochs=64,architecture=dict(width=768,size=256,rate=.32)),
       biology=dict(seed=80359,architecture=dict(no_id=True,width=640,size=192,rate=.3),prior=.6,dose=1.5),
       therapy=dict(seed=80371,architecture=dict(width=896,depth=4,size=256,rate=.24),prior=.28,dose=3.,sign=.15,potency=.9,epochs=64))
def cfg(name):
 x=dict(name=name,seed=80309,bio='aligned',architecture={},epochs=48,batch=1024,lr=.0019,prior=0.,sign=.32,potency=.48,dose=.45)
 x.update(specifications()[name]);return NS(**x)
def timing(c,d,b,test,scope):
 start=time.time();path=v.OUT/'opposition'/scope/c.name;done=path/'run.json'
 if done.exists():
    card=v.file(done);assert card['input']==b.info and card['cfg']==vars(c)
    for k,h in card['files'].items():v.check(path/k,h)
    return
 log('train',vars(c),b.info)
 ids=np.arange(S);source=ids.copy()
 rng=np.random.default_rng(312087)
 if c.bio=='swapped':
    for section in np.array_split(np.argsort(b.support),22):
        source[section]=rng.permutation(section)
 protein=t(d.protein[source])
 if c.bio=='none':protein=protein*0.
 torch.manual_seed(c.seed)
 net=Response(**c.architecture).to('cuda')
 shadow=copy.deepcopy(net).eval().requires_grad_(False)
 opt=torch.optim.AdamW(net.parameters(),lr=c.lr,weight_decay=.025,fused=True)
 steps=math.ceil(b.n/c.batch)
 plan=torch.optim.lr_scheduler.OneCycleLR(opt,c.lr,total_steps=c.epochs*steps,pct_start=.085,div_factor=6.,final_div_factor=10.)
 info=dict(cfg=vars(c),input=b.info,parameters=sum(p.numel()for p in net.parameters()),files={},history=[],
           validation=test.info if test else None,source={k:v.sha(v.HERE/k)for k in ['opposition22.py','opposition_fit22.py','themes22.py','proof22.py']},
           exposure=v.sha(v.OUT/'identity/eligibility.json'),chemistry=LIGAND,history_packet=PROFILE,torch=torch.__version__,card=torch.cuda.get_device_name())
 it=0;live=list(net.parameters());avg=list(shadow.parameters())
 for epoch in range(1,c.epochs+1):
    net.train();ls=[]
    # Uniform sampling of molecules. Draw a different active–weak pair per
    # molecule on each pass so very large historical panels do not dominate.
    chosen=b.ptr+(torch.rand(b.n,device='cuda')*b.count).long()
    for batch in torch.randperm(b.n,device='cuda').split(c.batch):
        it+=1
        opt.zero_grad(set_to_none=True)
        k=chosen[batch]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(b.fp[batch],protein,b.a[k],b.w[k]);loss,parts=losses(pred,b,k,c)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
        opt.step();plan.step()
        with torch.no_grad():
            if it%4==0:torch._foreach_lerp_(avg,live,max(.045,4./it))
        ls.append(torch.cat((loss.detach()[None],parts.detach(),norm[None])))
    res=torch.stack(ls).mean(0).tolist()
    assert np.isfinite(res).all()
    check=epoch in (4,12,24,c.epochs)
    val=validate(shadow,protein,test,b,c) if check and test is not None else None
    rec=dict(epoch=epoch,loss=res,hold=val,seconds=round(time.time()-start,1))
    info['history'].append(rec)
    if check:
        log(c.name,epoch,'sec',rec['seconds'],'train',round(res[4],4),'validate',val)
        if not test and epoch in (12,c.epochs):
            orders=apply(shadow,protein,d,b)
            p=path/f'e{epoch}.npz';v.npz(p,**orders)
            info['files'][p.name]=v.sha(p)
            model=dict(spec=vars(c),state=shadow.state_dict(),protein=protein,history=b.history.half(),eligible=d.eligible,epoch=epoch)
            p=path/f'e{epoch}.pt';v.atomic(p,lambda f:torch.save(model,f))
            info['files'][p.name]=v.sha(p)
            del model,orders
        v.report(path/'trace.json',info)
 v.report(done,info)
 log('complete',c.name,scope,'seconds',round(time.time()-start,1))
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('methods',nargs='+',choices=list(specifications()))
 p.add_argument('--masks',nargs='+',type=int,default=[0,-1])
 args=p.parse_args()
 torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
 assert torch.cuda.mem_get_info()[0]>7*v.Gi
 d=source()
 for fold in args.masks:
    if fold<0:b=panel(d);hold=None;mode='delivered'
    else:
        assert 0<=fold<4
        b=panel(d,fold);hold=panel(d,fold,True);mode=f'fold{fold}'
        assert not np.intersect1d(b.members,hold.members).size
        train_doc=np.r_[d.x.doc[b.left],d.x.doc[b.right]]
        test_doc=np.r_[d.x.doc[hold.left],d.x.doc[hold.right]]
        assert not np.intersect1d(train_doc,test_doc).size
    for method in args.methods:
        timing(cfg(method),d,b,hold,mode)
        gc.collect();torch.cuda.empty_cache()
    del b,hold
if __name__=='__main__':main()
