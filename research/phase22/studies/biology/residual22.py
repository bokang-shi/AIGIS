"""Fit set corrections with no overlap between receiving and training groups."""
from pathlib import Path
import os,sys,time,multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit
import challenge22 as source
import witness_send22 as witness
from challenge22 import BASE,MODELS,FAST,THREADS,sha,signed,save,note,log,load,roster,ORDERS,WIDTH,seal,parts,LATER,outcome

PLAN=Path(__file__).with_name('RESIDUAL.md')
TASK=Path(__file__).with_name('setloss22.py')
PIN='212c7fcbdac8a8805d8e694d52afe4b0067ac4607e7fcc6cbabc9d3ec80b9ce5'
PRIOR='54996a536dbf89699aedc35cb2bcb07178ec02c36c2b487521ccf4f10ed60f93'
SETS=('aligned','displaced','direct','separate')
SEEDS=(94117,487991,315911)
TAKE=(6,14,24)
def extra(k,q,axis,selected,mode):
    book=signed(BASE/'bTorchRead/issued.json',PIN)
    assert not book['labels']
    root=BASE/'bTorchP'/str(k)
    panel=book['inputs'][f'official_{k}']
    cert=signed(root/'official.json',panel)
    assert not cert['labels'] and cert['role']==k and cert['worker']==sha(witness.__file__)
    candidates=load(root/'official.npz',cert['orders'])
    np.testing.assert_array_equal(q,candidates['q']);np.testing.assert_array_equal(axis,candidates['axis'])
    ids=np.searchsorted(axis,selected)
    np.testing.assert_array_equal(axis[ids],selected)
    r=np.arange(len(q))[:,None]
    out={}
    for key in ['direct','multiview','focus','matched','placebo']:
        path,proof=witness.jobs('bTorchA',key,k,2300613)
        assert proof==cert['proof'][key]
        a=load(path/'scores.npz',proof['scores'])
        np.testing.assert_array_equal(a['q'],q);np.testing.assert_array_equal(a['axis'],axis)
        assert tuple(a['heads'])==witness.HEADS
        x=a['raw'][r,ids].astype('f')
        cols=[x]
        mask='ind' if mode=='ind'else 'chem'
        for route in (mask,witness.extra(key) if mode!='ind' and witness.extra(key)else mask):
            counts=[]
            for v in witness.PROFILES:
                item=candidates[witness.tag(key,route,v)]
                matched=selected[:,:,None]==item[:,None,:]
                counts.append(np.where(matched.any(2),1./(1.+matched.argmax(2)),0.))
            cols.append(np.stack(counts,2))
        out[key]=np.concatenate(cols,2,dtype='f')
    return out,panel

def slate(k,mode):
    z,old=roster()
    which=z['fold']==k
    q=z['q'][which];axis=z['axis']
    pin,cert=source.base.manifest('bPoolA',k,mode)
    data=load(FAST/'bPoolA'/f'role{k}'/(mode+'.npz'),cert['output'])
    ids=data['ids'][:,:10]
    np.testing.assert_array_equal(data['q'],q)
    np.testing.assert_array_equal(ids,z['target'][which,int(mode=='joint')])
    ctx,proof=source.read_context(mode,k,data,axis)
    before=old[mode+'__original'][which]
    st=ids[:,:,None]==before[:,None,:]
    assert np.all(st.sum(2)==1)
    past=st.argmax(2)
    rank=np.broadcast_to(np.arange(10),past.shape)
    order=np.stack([past-rank,past==0,rank==0,1./(1.+past),1./(1.+rank),np.log1p(rank)],2)
    raw=data['x'].astype('f').reshape(len(q),WIDTH,len(source.KINDS),9)[:,:10]
    challenge,packet=extra(k,q,axis,ids,mode)
    fields={}
    for policy,keys in [('aligned',('multiview','focus')),('direct',('direct','direct')),
                        ('displaced',('matched','placebo'))]:
        channels=[order,ctx[:,:10]]
        for key in ['direct',*keys]:
            channels.extend([raw[:,:,source.KINDS.index(key)],challenge[key]])
        fields[policy]=np.concatenate(channels,2,dtype='f')
        assert np.isfinite(fields[policy]).all()
    fields['separate']=fields['aligned']
    assert len({x.shape for x in fields.values()})==1
    return q,axis,ids,fields,dict(pool=pin,source=proof,attention=packet,attention_source=PIN,prior=ORDERS)

def fit(sub):
    import torch
    import setloss22 as net
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sel=SUB==sub
    tr=np.flatnonzero(~sel);te=np.flatnonzero(sel)
    assert len(te)and not np.intersect1d(GROUP[tr],GROUP[te]).size
    y,count=outcome(QUERY[tr],QUERY[te],AXIS,IDS[tr],LABELS)
    _,i,n=np.unique(GROUP[tr],return_inverse=True,return_counts=True)
    w=torch.from_numpy((1.+n[i.ravel()]/43.)**(-.52)).float();w/=w.mean()
    y=torch.from_numpy(y);count=torch.from_numpy(count)
    offset=net.prior(y);target,pairs=net.costs(y,count)
    seq=BASE/UNIT/MODE/f'role{K}'/f'part{sub}'
    directory=MODELS/UNIT/MODE/f'role{K}'/f'part{sub}';directory.mkdir(parents=True,exist_ok=True)
    cfg=dict(role=K,mode=MODE,part=sub,source=sha(__file__),task=sha(TASK),plan=sha(PLAN),inputs=PROOF,
             labels=LATER,train=seal(QUERY[tr]),held=seal(QUERY[te]),groups=seal(GROUP),split=seal(SUB),
             train_y=seal(y.numpy()),train_n=seal(count.numpy()),overlap=0,held_labels=False,
             training=len(tr),receiving=len(te),slots=10,torch=str(torch.__version__),takes=list(TAKE))
    path=seq/'issued.json'
    if path.exists():
        v=signed(path,sha(path))
        assert cfg==v['setup']and v['issued']==sha(seq/'forecasts.npz')
        assert all(sha(directory/(k+'.pt'))==x['model'] for k,x in v['models'].items())
        return sub,sha(path)
    models={};issued={}
    for variant,source_x in DATA.items():
        v=torch.from_numpy(source_x)
        sample=v[tr]
        mu=sample.mean((0,1));sd=sample.std((0,1),unbiased=False).clamp(min=.016)
        x=((v-mu)/sd).clamp(-7.,7.);hidden=x[te];x=x[tr]
        for seed in SEEDS:
            key=f'{variant}_{seed}'
            h=directory/(key+'.pt');marker=seq/(key+'.json')
            if marker.exists():
                card=signed(marker,sha(marker));assert card['setup']==cfg and card['model']==sha(h)
                saved=torch.load(h,map_location='cpu',weights_only=True)
                assert saved['seed']==seed and saved['variant']==variant
            else:
                torch.manual_seed(seed)
                model=net.Revise(x.shape[2],variant!='separate')
                opt=torch.optim.AdamW(model.parameters(),lr=.0024,weight_decay=.045)
                records=[];states={}
                for epoch in range(1,TAKE[-1]+1):
                    model.train()
                    for group in opt.param_groups:group['lr']=.00025+.00135*(1.+np.cos(np.pi*epoch/TAKE[-1]))
                    order=torch.randperm(len(tr))
                    step=[]
                    for j in order.split(224):
                        opt.zero_grad(set_to_none=True)
                        loss=net.loss(offset,model(x[j]),target[j],pairs[j],w[j])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.8)
                        opt.step()
                        step.append(loss.detach())
                    records.append(float(torch.stack(step).mean()))
                    if epoch in TAKE:
                        states[epoch]={k:v.detach().clone()for k,v in model.state_dict().items()}
                assert np.isfinite(records).all()
                temp=h.with_suffix('.new')
                torch.save(dict(states=states,mu=mu,sd=sd,offset=offset,seed=seed,variant=variant),temp)
                temp.replace(h)
                saved=torch.load(h,map_location='cpu',weights_only=True)
                card=dict(setup=cfg,model=sha(h),curve=records,variant=variant,seed=seed)
                note(marker,card)
            clone=net.Revise(x.shape[2],variant!='separate').eval()
            assert torch.equal(saved['mu'],mu) and torch.equal(saved['sd'],sd)
            assert torch.equal(saved['offset'],offset)
            models[key]=dict(model=sha(h),receipt=sha(marker),curve=card['curve'])
            pred=[]
            with torch.inference_mode():
                for epoch in TAKE:
                    clone.load_state_dict(saved['states'][epoch],strict=True)
                    values=torch.cat([clone(v)for v in hidden.split(256)])
                    assert torch.isfinite(values).all()
                    perm=torch.arange(9,-1,-1)
                    torch.testing.assert_close(clone(hidden[:25,perm]),values[:25,perm],rtol=1.e-4,atol=1.e-5)
                    pred.append(values.numpy())
            issued[key]=np.stack(pred)
        log('FIT',K,MODE,sub,variant)
    stamp=save(seq/'forecasts.npz',idx=QUERY[te],ids=IDS[te],prior=offset.numpy(),**issued)
    return sub,note(path,dict(setup=cfg,models=models,issued=stamp))

def run(unit,slot):
    global UNIT,K,MODE,QUERY,AXIS,IDS,DATA,PROOF,LABELS,GROUP,SUB
    assert sha(source.__file__)==PRIOR
    if int(slot)==1:
        import subprocess
        subprocess.run([sys.executable,'-B',str(TASK)],check=True)
        log('PASS','1024 lists, 45 swaps, two equivariance and gradient tests')
    UNIT=unit;slot=int(slot)-1;K=slot%4;MODE=('ind','joint')[slot//4]
    assert 0<=slot<8 and THREADS>=4
    QUERY,AXIS,IDS,DATA,PROOF=slate(K,MODE)
    LABELS=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['groups','fold','ok','pos','neg'])
    assert (LABELS['fold'][QUERY]==K).all()
    np.testing.assert_array_equal(np.flatnonzero(LABELS['ok']),AXIS)
    GROUP=LABELS['groups'][QUERY];SUB=parts(GROUP)
    log('READY',MODE,K,len(QUERY),np.bincount(SUB),DATA['aligned'].shape)
    with mp.get_context('fork').Pool(4)as pool:
        jobs=dict(pool.map(fit,range(4)))
    log('DONE',MODE,K,note(BASE/unit/MODE/f'role{K}'/'issued.json',dict(role=K,mode=MODE,
         parts=jobs,code=sha(__file__),task=sha(TASK),plan=sha(PLAN),source=PROOF,labels=False,
         release=os.environ['REL'],job=os.environ['PBS_JOBID'])))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*sys.argv[1:3])
