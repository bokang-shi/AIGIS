"""Reconstruct the distinct proposal populations used to learn the original trees.

Only an installed model, inferred proposals and query-local features enter this
module. All masks are produced by the model's own proposal head numbers.
"""
from pathlib import Path
import numpy as np
from contract20 import check,need
from source_kernels20 import index
from encode20 import _Request

CASCADE='1c69b3f77f3cc89de5f028a8edbca9fdb1ef6a5fe8ac5e769456ac8cdc59ce0e'
MODES=('issued','source','groups','molecular','set384','expert448','expert32')

def population(q,t,mask,bank,hits,call):
    """Rerun the original contrast on exactly one proposal population.

    A molecule with no nominees in the pool contributes no observations,
    including no denominator terms. Recover original proposal order by mask.
    """
    need(mask.dtype==bool and q.shape==t.shape==mask.shape and mask.any(),
         'Unexpected population selection')
    ix,local=np.unique(q[mask],return_inverse=True)
    local=local.astype('i4',copy=False)
    need(np.array_equal(ix[local],q[mask]) and np.all(local[1:]>=local[:-1]),'Proposal order changed')
    raw={}
    for key,bk in bank.items():
        ref,sim=hits[key]
        part=(np.ascontiguousarray(ref[ix]),np.ascontiguousarray(sim[ix]))
        raw[key]=call(local,t[mask],bk,part)
    return ix,local,raw

def grouped(m,q,t,h,sp,bank,hits,call,view):
    """Rebuild primary table and separately expanded table, then interleave."""
    ok=h<=5
    need(ok.any() and np.array_equal(np.unique(q[ok]),np.arange(len(m['distC']))),
         'Missing original proposals')
    base=None
    for mask in [ok,~ok]:
        if not mask.any():continue
        ix,local,raw=population(q,t,mask,bank,hits,call)
        fields={k:v[ix] for k,v in m.items()}
        special={k:v[mask]for k,v in sp.items()}
        u,names=view(fields,local,t[mask],False,raw,special)
        if base is None:
            base=raw
            columns=list(names)
            matrix=np.empty((len(q),u.shape[1]),u.dtype)
        need(list(names)==columns and matrix.dtype==u.dtype and u.shape==(int(mask.sum()),len(columns)),
             'Population-specific feature schema mismatch')
        matrix[mask]=u
    need(np.isfinite(matrix).all(),'Invalid merged covariates')
    return base,matrix,columns

def fixed_sets(impl,q,features,columns,models):
    """Preserve attention masking and tile geometry without new observations.

    The original full development table had a maximum 102 offers before
    the final two expansions. A longer external panel is never truncated.
    Each synthetic row is a private copy of the current first molecule.
    """
    import torch
    network=impl.sf
    z=network.preprocess(network.gpu(features),columns)
    counts=np.bincount(q)
    first=np.r_[0,np.cumsum(counts)[:-1]]
    need(counts.size<=384 and counts.min()>0,'Unexpected set dimension')
    width=max(102,int(counts.max()))
    col=np.arange(width)
    keep=col[None,:]<counts[:,None]
    values=np.where(keep,first[:,None]+col[None,:],0).astype('i4')
    ix=network.gpu(values)
    mask=network.gpu(keep)
    g=torch.as_tensor(index(len(counts),384),device=z.device)
    answer={}
    for name,nets in models.items():
        need(nets[0].names==columns,'Unexpected attention input schema')
        result=torch.stack([network.predict(net,z,ix,mask,g)for net in nets]).mean(0)
        result=result[:len(q)].cpu().numpy()
        need(len(result)==len(q),'Lost set positions')
        for j,k in enumerate(network.SetNet.outputs):
            if k!='weight':answer[name+'_'+k]=result[:,j]
    return answer

def calibrated(stage,five,m,hits,mol,coords,*,mode):
    """Rebuild the two feature tables without changing the fitted models."""
    from aigis.phase15._stack import cascade as c
    check(c.__file__,CASCADE,lf=True)
    c.torch.set_float32_matmul_precision('high')
    q,t,h,sp,rare,rn,bio=coords
    old=h==1
    ix,local,base=population(q,t,old,stage.bank,hits,c.near15.evidence)
    need(np.array_equal(ix,np.arange(len(five))) and np.array_equal(local,q[old]),'Missing source table')
    origin=c.align15.origin(m,base,np.ones(len(local),bool),t[old],stage.origin_models,stage.prior)
    ok=h<=5
    if mode!='source':
        raw,v,names=grouped(m,q,t,h,sp,stage.bank,hits,c.near15.evidence,c.poolview15.view)
    else:
        allraw={k:c.near15.evidence(q,t,bk,hits[k])for k,bk in stage.bank.items()}
        raw=c.align15.prefix(allraw,ok)
        v,names=c.poolview15.view(m,q,t,False,allraw,sp)
    graph=stage.graph.predict(m,(q,t))
    gt,gn=graph['features'],graph['names']
    mm,rank=c.molecular.molecular(mol,q,t)
    noise=mol.spread(q,t)
    evidence=mol.evidence(q,t)
    cp,cc,ww,wc=evidence
    base,bn=c.align15.base_feats(m,q[ok],t[ok],h[ok],raw,c.align15.prefix(sp,ok),
                                 gt[ok],gn,mm[ok],rank[ok],cp[ok],cc)
    full,fn=c.hybrid15.combine_rows(v,names,gt,gn,mm,rank,q,t,cp,cc,ww,wc,
                                   rare[:,:18],rn[:18],noise,h)
    full=np.column_stack((full,rare[:,18:]))
    fn+=rn[18:]
    if mode in ('set384','expert448','expert32'):
        pred=fixed_sets(c.backbone15,q[ok],base,bn,stage.nns)
    else:
        pred=c.backbone15.sets(q[ok],base,bn,stage.nns)
    if mode in ('expert448','expert32'):
        from aigis.phase15.molecular.encoders import matmul
        precision='highest' if mode=='expert32' else 'high'
        with matmul(precision):
            wt,wn=c.expert15.scores_w(stage.old,q,t,five[index(len(five),448)])
    else:
        wt,wn=c.expert15.scores_w(stage.old,q,t,five)
    columns=('observed','avg','corrected','response','logmean','uncertainty','ratio')
    wide={'net_'+u:wt[:,wn.index('net_'+u)]for u in columns}
    light=c.backbone15.linearize(base,bn,stage.gbt,stage.threads)
    ol=c.backbone15.get_old(q,t,h,light,pred,cp,ww,cc,wc,origin)
    H=c.backbone15.learned(full,fn,stage.upper,stage.threads)
    data=dict(src=origin,**{'H_'+k:a for k,a in H.items()},**ol,**wide)
    need(all(np.isfinite(x).all()for x in data.values()),'Invalid calibrated first stage')
    return data,evidence

class Tile(_Request):
    """Use the historical 768-row joint head with no cross-query features."""
    def joint(self,q,t,*,adapt='coupled'):
        need(not self.mol.early and len(self.features)<=768,'Wrong source cohort or shape')
        x=self.features.take(index(len(self.features),768))
        return self.engine.joint(x,q,t,adapt=adapt,early=False)

def heads(mode,entry,five,m,hits,mol,coords):
    stage=entry.proposal
    need(mode in MODES,'Unknown scope')
    if mode=='issued':
        return stage.first(five,m,hits,mol,coords),mol
    value=calibrated(stage,five,m,hits,mol,coords,mode=mode)
    if mode in ('molecular','set384','expert448','expert32'):
        padded=Tile(mol.mol)
        padded.memo=mol.memo
        mol=padded
    return value,mol
