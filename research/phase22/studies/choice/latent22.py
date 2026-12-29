"""Posterior contrasts over a frozen, predictive chemical representation.

The only evidence is the B/C/P23 training bank, unrestricted historical
classifiers trained on that bank and the fixed request axes. No screen labels,
measured masks, trial outcomes or opponent columns are read by this stage.
"""
from pathlib import Path
import os,sys,time
import numpy as np
import torch
import torch.nn.functional as F
import classifier22 as b
from io22 import signed,log,load,save,sha,note,HOME,SCR,THREADS
VERSION='2a7665dd6c987bc8cf581892f651161023ed7a3f5a0cd2d21fd5675f565c4fe0'
PINS='d1719ed14e63094cd3baf23f11e682d3596751573bde2868d10b0483cd0434f1'
AXIS='e65e86b085fcc709dc24f173d8996ebacffd987bed9db28c02ca5f5d9c13694f'
BASE=HOME/'results/choice'
MODEL=HOME/'models/choice'
TEMP=SCR.parent/'choice'
def events(a,targets,device,permuted=False):
    """One sparse sufficient statistic per sign, endpoint and target."""
    n,t=len(a.count),len(targets)
    mapping=np.full(b.T,-1,'i8')
    mapping[targets]=np.arange(t)
    xp=a.lane.astype('i8')
    mol=np.repeat(np.arange(n),a.count)
    ep=xp//b.T
    ti=mapping[xp%b.T]
    valid=ti>=0
    lane=(2*ep+(a.sign<0))*t+ti
    assert np.all(a.sign[ep==2]==1)
    row=lane[valid]
    col=mol[valid]
    if permuted:
        col=np.random.default_rng(616271).permutation(n)[col]
    ids=torch.as_tensor(np.stack((row,col)),device=device)
    mat=torch.sparse_coo_tensor(ids,torch.ones(len(row),device=device),(5*t,n),device=device).coalesce()
    count=torch.as_tensor(np.bincount(row,minlength=5*t),device=device,dtype=torch.float32)
    assert torch.equal(torch.sparse.mm(mat,torch.ones((n,1),device=device))[:,0],count)
    return mat,count[:,None]
def fields(v):
    x,y,z,r,u=v.chunk(5,dim=0)
    p=torch.stack((x,z),0)
    w=torch.stack((y,r),0)
    return p,w,u[None,:,:]
def savebank(store,prefix,rows):
    for key,t in rows.items():
        assert t.ndim==3 and t.shape[0] in (1,2) and torch.isfinite(t).all()
        store[prefix+'_'+key]=t.transpose(1,2).cpu().numpy()
def density(x,query,design,bank,label):
    """Regularised shared covariance, class-conditional centroids and
    signed density ratios. All moments use training molecules exclusively.
    """
    x=x.float()
    mean=x.mean(0)
    train=x-mean
    q=query.float()-mean
    design_mat,count=design
    mu=torch.sparse.mm(design_mat,train)/count.clamp_min(1.)
    cov=train.T@train/len(train)
    eig,V=torch.linalg.eigh(cov.double())
    eig=eig.clamp_min(0.).float()
    V=V.float()
    cp,cw,cu=fields(count)
    for scale,reg in [('angular',None),('white',.14),('ridge',2.)]:
        if reg is None:V0=V
        else:V0=V/(eig+reg*eig.mean()).sqrt()
        z=mu@V0
        xq=q@V0
        dot=z@xq.T
        population=eig.sum() if reg is None else (eig/(eig+reg*eig.mean())).sum()
        norm=z.square().sum(1,keepdim=True)
        s=(norm/(norm+population/(1.+count)+1.e-6)).sqrt()
        # Contributions are shrunk toward the global density when rare.
        evidence=(dot-.5*norm*s)*s
        scaled=dot/(norm+.01*population/(1.+count)+1.e-7).sqrt()
        p,w,u=fields(evidence)
        ap,aw,au=fields(scaled)
        result=dict(
            choice=p-w,joint=p+.48*u-.5*w,likelihood=(p-w)/(1.+(p.abs()+w.abs()).mean(1,keepdim=True)),
            profile=u,coverage=(cp*p+cw*w)/(cp+cw+.1),
            positive=p,angle=ap-aw,support=ap+.48*au,contrast=ap+.35*au-.7*aw)
        savebank(bank,label+'_'+scale,result)
    del train
def local(x,query,design,bank,label):
    """Empirical Bayes support with an independent bandwidth per query."""
    mat,c=design
    cp,cw,cu=fields(c)
    he=F.normalize(x)
    qe=F.normalize(query)
    bins={}
    for chunk in qe.split(64):
        k=he@chunk.T
        # Normalised weights have mean one over the frozen donor axis.
        for scale,beta in [('mild',7.),('steep',26.),('nearest',60.)]:
            w=torch.softmax(beta*k,dim=0)*len(x)
            res=torch.sparse.mm(mat,w)
            bins.setdefault(scale,[]).append(res)
    for scale,values in bins.items():
        p,w,u=fields(torch.cat(values,1))
        a=((p+12)/(cp+12)).log()
        b=((w+12)/(cw+12)).log()
        h=((u+12)/(cu+12)).log()
        direct=torch.log((p+u+30)/(cp+cu+30))
        neg=(w+1)/(cw+1)
        confidence=(cw/(cw+50)).sqrt()
        bank1=dict(relative=a-b,positive=a,positive_all=direct,relative_all=direct-b,
          joint=a+.55*h-.7*b,prior=h,measured=((p+w+12)/(cp+cw+12)).log(),
          conservative=direct-b*confidence,centred=a-(a+b+h)/3.,
          vote=(p+.45*u+12).log()-.7*(w+12).log(),
          ratio=(p+.38*u+32).log()-(neg*cp+.38*cu+32).log())
        savebank(bank,label+'_'+scale,bank1)
def scorefields(net,hidden,test,eligible,bank):
    i=eligible.long()
    w=net.classify.weight[i].T
    b0=net.classify.bias[i]
    mu=hidden.mean(0)
    cov=hidden.T@hidden/len(hidden)-mu[:,None]*mu
    intercept=mu@w+b0
    sd=((cov@w)*w).sum(0).clamp_min(1.e-4).sqrt()
    raw=test@w+b0
    z=(raw-intercept)/sd
    # Predict each target logit from every other logit under the joint
    # training covariance. An off-diagonal residual quantifies specific support.
    corr=(w.T@cov@w)/(sd[:,None]*sd)
    out=dict(raw=raw,center=raw-intercept,z=z)
    for mode,l2 in [('loose',3.),('medium',.75),('sharp',.1)]:
        precision=torch.linalg.inv(corr.double()+torch.eye(len(i),device=corr.device)*l2).float()
        innovation=(z@precision)/precision.diag()
        out[mode]=innovation
        out[mode+'z']=innovation*precision.diag().sqrt()
    for name,v in out.items():bank['logit_'+name]=v[None].cpu().numpy()
@torch.inference_mode()
def main(label,key):
    t0=time.monotonic()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(24874);torch.set_num_threads(THREADS)
    torch.backends.cuda.matmul.allow_tf32=(device.type=='cuda')
    assert sha(b.__file__)==VERSION
    receipt=signed(BASE/'check4B/issued.json',PINS)
    assert receipt['axis']==AXIS
    root=MODEL/'class4A'/key
    proof=signed(root/'issued.json',receipt['inputs'][key])
    assert proof['training_only'] and not proof['test_outcomes']
    mode,seed,epochs=receipt['recipes'][key]
    assert tuple(b.RUNS[key])==(mode,seed,epochs)
    assert sha(root/'final.pt')==proof['final']
    record=torch.load(root/'final.pt',weights_only=True,map_location=device)
    assert record['cfg']==proof['cfg'] and record['epoch']==epochs
    net=b.Classifier(mode).to(device)
    net.load_state_dict(record['model']);net.eval()
    a=b.raw()
    fp=Path(os.environ['XIX'])/'inputs/choiceBCP/shape19.npz'
    panel=load(fp,AXIS,['q','t'])
    np.testing.assert_array_equal(a.query,panel['q'])
    targets=panel['t'].astype('i8')
    assert len(targets)==396 and np.all(np.diff(targets)>0)
    log('FEATURES',key,len(a.x),device)
    x=torch.as_tensor(a.x,device=device)
    shift=torch.arange(8,dtype=torch.uint8,device=device)
    desc=torch.empty((len(x),1000),device=device)
    rep=torch.empty((len(x),500),device=device)
    for start in range(0,len(x),4096):
        sl=slice(start,start+4096)
        desc[sl]=net.hidden[:3](b.decode(x[sl],shift))
        rep[sl]=net.hidden[3:](desc[sl])
    assert torch.isfinite(desc).all()and torch.isfinite(rep).all()
    trial='epoch'+str(epochs)+'.npz'
    v=load(root/trial,proof['points'][trial],['query','values'])
    np.testing.assert_array_equal(v['query'],a.query)
    replay=b.predict(net,b.NS(x=x,shift=shift))
    torch.backends.cuda.matmul.allow_tf32=False
    err=float(np.abs(replay-v['values']).max())
    rmse=float(np.square(replay-v['values']).mean()**.5)
    log('REPLAY',err,rmse)
    # BLAS kernels and TF32 reductions can differ across devices. Save
    # both quantities and do not substitute this run for the original one.
    assert rmse<.03 and err<.5
    del replay,v
    bank={}
    scorefields(net,rep[:b.N],rep[b.N:],torch.as_tensor(targets,device=device),bank)
    design=events(a,targets,device)
    moved=events(a,targets,device,True)
    for suffix,hidden in [('early',desc),('late',rep)]:
        log('ISSUE',suffix,round(time.monotonic()-t0,1))
        density(hidden[:b.N],hidden[b.N:],design,bank,suffix)
        local(hidden[:b.N],hidden[b.N:],design,bank,suffix)
        local(hidden[:b.N],hidden[b.N:],moved,bank,suffix+'_permuted')
    assert all(v.shape[1:]==(b.Q,len(targets)) and np.isfinite(v).all()for v in bank.values())
    dest=BASE/label
    packet=TEMP/label/(key+'.npz')
    assert not packet.exists() and not (dest/(key+'.json')).exists()
    sig=save(packet,query=a.query,targets=targets,**bank)
    pin=note(dest/(key+'.json'),dict(source=sha(__file__),input=PINS,axis=AXIS,model=proof['final'],key=key,
        fields=list(bank),training=b.N,queries=b.Q,eligible=len(targets),packet=sig,replay=err,rmse=rmse,labels=False,
        peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,seconds=time.monotonic()-t0))
    log('VERIFIED',key,pin,len(bank),round(time.monotonic()-t0,2))
if __name__=='__main__':main(*sys.argv[1:])
