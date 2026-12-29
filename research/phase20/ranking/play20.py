"""Fit separate outer roles and issue immutable full-width scores before reading held outcomes."""
from pathlib import Path
import os,json,sys,time,math,hashlib
import numpy as np
import torch
from slate20 import Matcher,PLANS,objective,test
from deck20 import ROOT,D,sha,pin,H
STAMP='9c726e54bec1017a7b04a8e8b44b13943af6509e144d27dec5ad2267c8bfe5a6'
HERE=Path(__file__).resolve().parent
OUT=H/'results/ranking/slate_a'
MODEL=H/'models/ranking/slate_a'
SEEDS=[411287,656933,808331]
EPOCHS=13
BLOCK=80
def say(*v):print(*v,flush=True)
def save(path,record):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,sort_keys=True,indent=1)+'\n')
    tmp.replace(path);return sha(path)
def read(k,testmode=False):
    d=json.loads(pin(ROOT/'deck.json',STAMP).read_text())
    assert d['roles']==4 and not d['query_labels']and d['development']
    assert d['code']==sha(HERE/'deck20.py')
    fields=dict(np.load(pin(ROOT/'shared.npz',d['common'])))
    ids=fields['ids'];q=fields['q'];fold=fields['fold'];groups=fields['groups']
    train=fold!=k;assert not np.intersect1d(groups[train],groups[~train]).size
    beta=fields['beta']
    assert len(ids)==2117 and len(q)==18323 and np.all(np.diff(ids)>0)
    assert beta.shape==(2,2117,2117)and not np.diagonal(beta,axis1=1,axis2=2).any()
    beta=torch.from_numpy(beta).to('cuda',torch.bfloat16)
    count=0;sums=np.zeros((2,78),'d')
    chunks=[];labels=[];check=[];target=None
    for g in range(4):
        folder=ROOT/f'k{k}'
        r=json.loads(pin(folder/f'from{g}.json',d['cards'][f'{k}_{g}']).read_text())
        assert r['outer']==k and r['receiver']==g and r['training']==(k!=g)
        rows=dict(np.load(pin(folder/f'order{g}.npz',r['order'])))
        assert np.array_equal(ids,rows['ids']) and np.array_equal(q[fold==g],rows['q'])
        matrix=pin(D/f'k{k}'/f'from{g}.npy',r['file'])
        x=np.load(matrix,mmap_mode='c')
        assert x.shape==(sum(fold==g),2117,78)and x.dtype==np.float16
        if testmode:x=x[:160]
        tensor=torch.from_numpy(x).cuda()
        if k==g:
            assert 'y'not in rows and not rows['train_count'] and not rows['agg'].any()
            target=tensor
        else:
            count+=int(rows['train_count']);sums+=rows['agg']
            y=rows['y'][:len(x)]
            assert y.shape==x.shape[:2]and np.isin(y,[-1,0,1]).all()
            labels.append(torch.from_numpy(y).cuda());chunks.append(tensor);check.append(rows['q'])
        say('INPUT',k,g,len(tensor))
    assert count==int(train.sum())*len(ids)
    np.testing.assert_array_equal(np.sort(np.concatenate(check)),q[train])
    mu=sums[0]/count
    inv=1/np.sqrt(np.maximum(sums[1]/count-mu**2,1e-8))
    stats=[torch.from_numpy(v[:69].astype('f')).cuda()for v in (mu,inv)]
    return dict(x=torch.cat(chunks),y=torch.cat(labels),target=target,stats=stats,beta=beta,q=q[~train],ids=ids)
def train(k,kind,seed,bank,testmode):
    run=f'k{k}_{kind}_{seed}'
    folder=OUT/run;weights=MODEL/(run+'.pt');mark=folder/'record.json'
    plan=dict(protocol=STAMP,seed=seed,outer=k,architecture=kind,settings=PLANS[kind],
              file={name:sha(HERE/name)for name in ('slate20.py','play20.py','deck20.py')},
              epochs=EPOCHS,batch=BLOCK,peak=0.0018,query_labels=False)
    if not testmode and mark.is_file():
        m=json.loads(mark.read_text());assert m['plan']==json.loads(json.dumps(plan))
        pin(weights,m['model']);pin(folder/'scores.npz',m['predictions']);return sha(mark)
    now=time.time()
    x,y,v=bank['x'],bank['y'],bank['target']
    relation=PLANS[kind][1]
    beta=bank['beta'][relation-1]if relation else None
    torch.manual_seed(seed)
    model=Matcher(kind,*bank['stats']).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.021,fused=True)
    epochs=1 if testmode else EPOCHS
    total=epochs*math.ceil(len(x)/BLOCK)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0018,total_steps=total,pct_start=.14,div_factor=12,final_div_factor=12)
    t=0;curve=[]
    for epoch in range(epochs):
        live=torch.zeros(2,device='cuda');model.train()
        for sel in torch.randperm(len(x),device='cuda').split(BLOCK):
            opt.zero_grad(set_to_none=True)
            b=x.index_select(0,sel)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(b,beta)
            loss=objective(pred,y.index_select(0,sel),kind,t/max(total-1,1))
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();schedule.step();t+=1
            live[0]+=loss.detach()*len(sel);live[1]+=norm*len(sel)
        trace=(live/len(x)).cpu().tolist();curve.append(trace)
        if not np.isfinite(trace).all():raise ArithmeticError(run)
        if epoch in (0,4,9,epochs-1):say('FIT',run,epoch+1,trace,round(time.time()-now,2))
    assert t==total
    model.eval()
    with torch.inference_mode():
        columns=torch.cat([model(u,None if beta is None else beta.float())for u in v.split(32)])
        probe=model(v[:1],None if beta is None else beta.float())
        drift=float((probe-columns[:1]).abs().max().cpu())
        assert drift<.003 and torch.isfinite(columns).all(),drift
        # Ordered, conditional sign and reporting have separate meanings.
        scores=columns.cpu().numpy().astype('f2')
        assert np.isfinite(scores).all()
    say('TEST' if testmode else 'ISSUE',run,round(time.time()-now,2),drift,round(torch.cuda.max_memory_allocated()/2**20))
    if testmode:return
    folder.mkdir(parents=True,exist_ok=True);MODEL.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),weights)
    rebuild=Matcher(kind,*bank['stats']).cuda()
    rebuild.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True))
    with torch.inference_mode():
        reproduce=rebuild.eval()(v[:32],None if beta is None else beta.float())
        assert torch.equal(reproduce,columns[:32])
    np.savez(folder/'scores.npz',q=bank['q'],ids=bank['ids'],logits=scores)
    return save(mark,dict(plan=plan,model=sha(weights),predictions=sha(folder/'scores.npz'),curve=curve,
          device=torch.cuda.get_device_name(0),torch=str(torch.__version__),drift=drift,
          roles=['active','record','conditional','alt_record'],test_count=len(scores)))
def main(job,index):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    testmode=job=='check'
    if testmode:test()
    k=(index-1)%4;seed=SEEDS[(index-1)//4]
    plan={'check':['local','ap','mapped'],'study':list(PLANS),'repeat':['slate','ap','mapped','sham']}[job]
    bank=read(k,testmode)
    archive={arm:train(k,arm,seed,bank,testmode)for arm in plan}
    if not testmode:say('ROLE',k,seed,save(OUT/f'k{k}_{seed}.json',archive))
    else:say('READY')
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
