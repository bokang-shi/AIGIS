"""Reconstruct signed donor evidence, independently for each new molecule."""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from contract20 import check, need

CENTRES='b667403ee684faeb22c24287a4500219ef7d484b9a990b462f772315e9a79ea8'
ENCODER='96cb618fc5ac2c7883122d00b67b97f7c5baddc8bf17e845b7897a27a7c63b1d'
HIDDEN='7872d9c01134843d32c8ea994a3a40e7e02ca066a7b70938835a1a5757c17242'
HISTORY='8ece33c3e916b17dcbffc28f8af22f2b77bf83f988b28b75d6369531ea86cbfc'
MAP='1eec29c2ed1ef7f95a00c304d1b577d63327a415b65cc96f450fd887a36b5ca2'
T=2637
SHAPES=('repr','hidden','all')


def image(q,t,front,n):
    import torch
    result=torch.zeros((n,T),dtype=torch.float32)
    result[q,t]=torch.exp(((torch.from_numpy(np.ascontiguousarray(front))-1)*.51).clamp(-12,4)).half().float()
    return torch.nn.functional.normalize(result,dim=1).half().float()


def views(packed):
    import torch
    return tuple(torch.from_numpy(np.unpackbits(packed[:,k],axis=1).astype('f')) for k in range(5))


def context(engine,packed,graph,text):
    import torch
    from aigis.phase15.molecular.engine import fingerprint_input,normalise
    f=fingerprint_input(engine.as_tensor(packed))
    g=normalise(engine.as_tensor(graph),engine.normalisation['graph'])
    l=normalise(engine.as_tensor(text),engine.normalisation['language'])
    with torch.inference_mode():
        return torch.cat([engine.net.hidden((f,g,l),k) for k in (0,2)],dim=1)


def gather(z,history,ids,a):
    """Equivalent to a zero-addition weighted label transfer.

    All positions are requested inputs. Equal scores break by ascending
    historical bank index after the training-only projection.
    """
    import torch
    from scipy.sparse import csr_matrix
    k=int(a['n'])
    indices=torch.argsort(z,dim=1,descending=True,stable=True)[:,:k]
    scores=torch.gather(z,1,indices).numpy()
    need(scores.shape==(len(ids),k) and np.isfinite(scores).all()and scores.min()>-5.,'Insufficient donors')
    peak=scores[:,:1]
    weights=np.exp(np.maximum(-30.,(scores-peak)*np.float32(a['temperature']))).astype('f')
    # Sequential sums keep the normalisation close to the old C++ loop.
    den=np.cumsum(weights,1)[:, -1:]
    ess=den**2/np.cumsum(weights**2,1)[:,-1:]
    tx=csr_matrix((weights.ravel(),indices.numpy().astype('i4').ravel(),
                   np.arange(len(ids)+1,dtype='i4')*k),shape=(len(ids),len(history)))
    mult=expit((peak-a['low']-.23*a['radius'])*8./a['radius'])*np.clip(ess/1.6,.5,1.)**.25
    rr=np.arange(len(ids))[:,None]
    def vec(mat):
        vals=(tx@mat).toarray()[rr,ids.clip(min=0)]/den
        return np.where(ids>=0,np.log1p(vals*np.float32(a['scale']))*mult,0.).astype('f')
    return vec(history.pos),vec(history.neg)


class OtherStudies:
    """Historical donor index and the original, development-selected linear map."""
    def __init__(self,root,local,folder,history,*,fold):
        import torch
        from aigis.phase15.molecular.engine import MolecularEngine
        self.hist=history
        need(fold is None,"This reader binds the full history")
        self.scales=json.loads(check(folder/'scales.json',CENTRES).read_text())['scale']['original']['fields']
        need(set(self.scales)==set(SHAPES),'Incorrect proposal scales')
        with np.load(check(local/'tuned/solo_r1/map.npz',MAP)) as f:
            self.coef=f['chosen'][0].astype('f')
            need(self.coef.shape==(2,32) and np.isfinite(self.coef).all(),'Wrong solo map')
        bank=Path(root)/'phase15_2026-12-19/molecular/fusion01'
        check(bank/'model.pt',ENCODER)
        with np.load(check(Path(root)/'phase15_promotion_2026-12-20/witness/full/history.npz',HISTORY))as d:
            role=d['fold']
            keep=(d['bank']==0)
            idx=np.flatnonzero(keep)
            np.testing.assert_array_equal(history.fp,d['fp'][idx])
            np.testing.assert_array_equal(history.fold,role[idx])
        need(len(idx)==len(history) and not np.any(history.bank),'Unexpected donor bank')
        raw=np.load(check(bank/'23/hidden.npy',HIDDEN),mmap_mode='r',allow_pickle=False)
        need(raw.shape==(18324,2,512),'Invalid donor chemistry representation')
        x=torch.from_numpy(raw[idx]).float().flatten(1)
        self.mean=x.mean(0)
        self.repr=torch.nn.functional.normalize(x-self.mean,dim=1).half().float()
        self.dense=image(*(history.key//T,history.key%T),history.front,len(history))
        self.fp=views(history.fp)
        self.sizes=[s.sum(1) for s in self.fp]
        self.engine=MolecularEngine(root,device='cpu')

    def lookup(self,batch,graph,text,ids):
        import torch
        need(ids.shape==(len(batch),46) and not np.any(batch.bank),'Unsupported proposal packet')
        x=context(self.engine,batch.fp,graph,text)
        query=torch.nn.functional.normalize(x-self.mean,dim=1).half().float()
        emb=(query@self.repr.T).half().float()
        proj=image(batch.q,batch.t,batch.raw['front'],len(batch))
        p=(proj@self.dense.T).half().float()
        dice=[]
        for f,m,s in zip(views(batch.fp),self.fp,self.sizes):
            dice.append(2.*(f@m.T)/(f.sum(1)[:,None]+s).clamp_min(1))
        morg=dice[0]/(2-dice[0])
        need(not (morg>=.999999).any().item(),'Query aliases the donation bank')
        orig=.68*(sum(dice)*.2)+.32*morg
        aligned=(emb,.60*orig+.40*emb,.42*orig+.30*emb+.28*p)
        result=[]
        novelty=1.-expit(16.*(batch.reference_peak[:,None]-.55))
        for label,similarity in zip(SHAPES,aligned):
            plus,minus=gather(similarity,self.hist,ids,self.scales[label])
            result.extend((plus,minus,plus*novelty))
        return np.stack(result,2).astype('f')
