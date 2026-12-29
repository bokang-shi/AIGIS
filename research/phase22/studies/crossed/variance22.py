"""Estimate transfer, group and interaction variance by training-only REML.

The predictors use labelled training rectangles, response-free representations
and training anchors. No label, frequency or mean of held-out rows is a feature.
All cross-covariances vanish for group-specific incidental effects by design.
"""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
import base20 as b

b.SCR = Path(os.environ['XX_SCR'])/'crossed'
ROOT = Path(os.environ['XXII'])
DEVICE = torch.device('cuda')
DRUG = {'chem': ['drug_fp','drug_raw'], 'graph': ['drug_graph','drug_middle','drug_end'],
        'physchem': ['properties']}
PROT = {'sequence': ['prot_local','pair_tr','pair_quad','pair_curvature'],
        'language': ['prot_esm','prot_protbert','prot_pattern'],
        'function': ['bio_domain','bio_molecular','bio_pathway'],
        'pocket': ['bio_cavity','bio_region','bio_whole']}
SIGNATURE = {'bindingdb':'38f8cc7deba28e89a042bb090648743e542a3c3819e5962a27050875d541da5a',
             'biosnap':'7ce137c843c5962ea461bed9c8617c8cf047dd5b6264b3b55dee3a7e8ea60c57'}
def tensor(x,kind=torch.float32):
    return torch.as_tensor(x,dtype=kind,device=DEVICE)

def gram(v,refs,mode):
    # Each square response-free matrix supplies a set of coordinates at
    # training reference points. Do not assume these raw matrices are PSD.
    x=v if mode=='properties' else v[:,refs]
    if mode=='properties':
        x=(x-x[refs].mean(0))/x[refs].std(0).clamp_min(1.e-5)
        x=x.clamp(-6,6)
    active=(x.abs().sum(1,keepdim=True)>1.e-7).float()
    x=(x-(x[refs]*active[refs]).sum(0)/active[refs].sum().clamp_min(1))*active
    x=torch.nn.functional.normalize(x,dim=1,eps=1e-5)
    return x @ x.T

def lift(axes,views,rows,n,shuffle):
    unique,row=np.unique(rows,return_inverse=True)
    anchor=tensor(np.unique(row[:n]),torch.long)
    ix=tensor(row,torch.long)
    uid=tensor(shuffle[unique] if shuffle is not None else unique,torch.long)
    result={}
    for label,keys in axes.items():
        kernel=0
        for key in keys:
            v=views[key][uid]
            if key!='properties':v=v[:,uid]
            kernel=kernel+gram(v,anchor,key)/len(keys)
        result[label]=kernel.index_select(0,ix)[:,ix[:n]].contiguous()
    return result

def design(views,z,i,j,arm,seed):
    ix=np.r_[i,j];n=len(i);both=arm!='chemistry'
    shuffle=None
    if arm=='reassigned':
        shuffle=np.random.default_rng(seed+303).permutation(views['prot_local'].size(0))
    D=lift(DRUG,views,z['drug'][ix],n,None)
    P=lift(PROT,views,z['t'][ix],n,shuffle) if both else {}
    pieces={}
    def add(key,k,prior,bucket):
        # Unit average marginal variance within the training observations.
        k=k/k[:n].diagonal().mean().clamp_min(.05)
        assert k.isfinite().all(),key
        pieces[key]=(k,prior,bucket)
    for k,v in D.items():add(k,v,.08,'molecule')
    d=.47*D['chem']+.40*D['graph']+.13*D['physchem']
    add('local_drug',d.square(),.05,'molecule')
    if both:
        for k,v in P.items():add(k,v,.03,'target')
        p=sum(P.values())/len(P)
        add('local_protein',p.square(),.035,'target')
        for m in ['chem','graph']:
            for r in P:add(m+'__'+r,D[m]*P[r],.025,'cross')
        add('physchem__protein',D['physchem']*p,.025,'cross')
        add('near_pair',(d*p).square(),.04,'cross')
        add('local_drug__protein',d.square()*p,.035,'cross')
        add('drug__local_protein',d*p.square(),.035,'cross')
    # IDs act solely as correlated noise during training. Neither test
    # axis can activate such a block. Chemistry control uses drug IDs only.
    for key in (['drug','dc','t','tc'] if both else ['drug','dc']):
        x=tensor(z[key][ix],torch.long)
        add('group_'+key,(x[:,None]==x[None,:n]).float(),.045,'private')
    if both:
        add('panel',pieces['group_dc'][0]*pieces['group_tc'][0],.06,'private')
        add('one_target',pieces['group_t'][0]*d,.05,'private')
        add('one_ligand',pieces['group_drug'][0]*p,.05,'private')
    add('residual',torch.eye(len(ix),n,device=DEVICE),.42,'private')
    return pieces

def estimate(pieces,y,steps,shrink):
    # Analytic restricted likelihood gradient for an unknown constant mean.
    # For each variance K_s, d loss / d s = <P - aa', K_s> / 2, a=Py.
    keys=list(pieces)
    prior=tensor([pieces[k][1] for k in keys]).log()
    n=y.numel()
    M=[v[0][:n] for v in pieces.values()]
    theta=prior.clone();m=torch.zeros_like(theta);u=m.clone()
    eye=M[-1]; trace=[];best=float('inf');saved={}
    def project(name,coef,alpha):
        scores={h:0 for h in ['molecule','target','cross']}
        for w,(v,_,h) in zip(coef,pieces.values()):
            if h!='private':scores[h]=scores[h]+w*(v[n:]@alpha)
        for h,a in scores.items():
            if torch.is_tensor(a):saved[name+'_'+h]=a.cpu().numpy()
        saved[name+'_total']=sum(scores.values()).cpu().numpy()
        saved[name+'_coef']=coef.cpu().numpy()
        saved[name+'_alpha']=alpha.cpu().numpy()
    for step in range(steps+1):
        w=theta.exp(); C=eye*.003
        for a,v in zip(w,M):C.addcmul_(v,a)
        L=torch.linalg.cholesky(C)
        J=torch.cholesky_solve(eye,L).contiguous()
        e=J.sum(1);den=e.sum()
        J.addr_(e,e/den,alpha=-1)
        alpha=J@y;reg=theta-prior
        nll=(L.diagonal().log().sum()+.5*(den.log()+torch.dot(y,alpha)))
        loss=nll+.5*shrink*reg.square().sum()
        val=float(loss);assert np.isfinite(val)
        trace.append([float(nll),val,*w.tolist()])
        if step==0:project('fixed',w,alpha)
        if val<best:
            best=val; keep=(w.clone(),alpha.clone(),step)
        if step==steps:break
        J.addr_(alpha,alpha,alpha=-1)
        # Linear reductions avoid a second multi-gigabyte stack of all bases.
        grad=.5*w*torch.stack([torch.dot(J.view(-1),a.view(-1)) for a in M])+shrink*reg
        m.mul_(.85).add_(grad,alpha=.15);u.mul_(.97).addcmul_(grad,grad,value=.03)
        lr=.26*(.12+.88*np.cos(.5*np.pi*step/steps)**2)
        theta=(theta-lr*m/(1-.85**(step+1))/(torch.sqrt(u/(1-.97**(step+1)))+1.e-6)).clamp(-10,1)
        del C,L,J
    w,alpha,iteration=keep;project('learned',w,alpha)
    return dict(**saved,trace=np.asarray(trace),keys=np.asarray(keys),selected=iteration)

def worker(tag,series,arms,steps,start,count,stride,shrink):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    b.log('DEVICE',torch.cuda.get_device_name(),torch.__version__)
    a,stamp=b.views(tag,[k for keys in (DRUG|PROT).values() for k in keys])
    assert stamp==SIGNATURE[tag],stamp
    views={k:tensor(np.array(v,dtype='f',copy=True)) for k,v in a.items()}
    assert all(bool(v.isfinite().all()) for v in views.values())
    root=ROOT/'models'/'crossed'/series/tag
    root.mkdir(exist_ok=True,parents=True)
    source=b.sha(Path(__file__))
    for index in range(start,min(96,start+stride*count),stride):
        sd=b.SEEDS[index//16];c=index%16
        z=b.pack(tag,sd);i,j=b.cut(z['fold'],c);b.disjoint(z,i,j)
        y=tensor(z['y'][i]);mu=y.mean();sig=y.std();y=(y-mu)/sig
        for arm in arms.split(','):
            f=root/f'{sd}_{c}_{arm}.npz';rec=f.with_suffix('.json')
            cfg=dict(source=source,axis=stamp,seed=sd,cell=c,arm=arm,steps=steps,shrink=shrink,
                     training=b.digest(i),forecast=b.digest(j))
            if rec.is_file():
                r=b.get(rec);assert r['cfg']==cfg and b.sha(f)==r['digest']
                continue
            b.log('FIT',sd,c,arm,len(i),len(j))
            t=time.time()
            pieces=design(views,z,i,j,arm,sd)
            result=estimate(pieces,y,steps,shrink)
            assert np.isfinite(result['learned_total']).all()
            b.save(f,**result,i=i,j=j,mean=float(mu),scale=float(sig))
            del pieces
            dt=round(time.time()-t,2)
            b.write(rec,dict(cfg=cfg,digest=b.sha(f),time=dt,release=os.environ['REL'],
                             job=os.environ['PBS_JOBID'],peak=torch.cuda.max_memory_allocated()))
            b.log('SAVED',f.name,'seconds',dt,'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),
                  'loss',result['trace'][0,1],result['trace'][result['selected'],1])
if __name__=='__main__':
    tag,series,arms,steps,part,parts,count,shrink=sys.argv[1:]
    worker(tag,series,arms,int(steps),int(part)-1,int(count),int(parts),float(shrink))
