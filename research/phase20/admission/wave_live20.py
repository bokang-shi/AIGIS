"""Historical single-query service. The deployed data loader never opens the benchmark."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib,os
import numpy as np
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import admit20 as c
import curve20 as census
import wave20 as gp
import wave_fit20 as learners
import wave_inputs20 as support
import wave_order20 as policy
from wave_pack20 import graph

LIVE=c.MODEL/'wave_live_A'
def digestfp(z):
    p=np.empty(len(z),'V32')
    for i,v in enumerate(z):p[i]=hashlib.sha256(v).digest()
    return p

class Gallery:
    """Require caller identity clearance in the original namespace, then check first FP.
    For one role, supply its integer. Use 'mean' for a fresh four-model forecast.
    Caller must retain upstream outputs where 'use' is False.
    """
    def __init__(self,stamp,threads=1,root=LIVE,model_root=None):
        self.h=c.note(root/'manifest.json',stamp)
        if self.h['deployment_source']!=c.code(self.h['deployment_source']):raise IOError('changed implementation')
        if self.h['includes_queries'] or self.h['includes_labels']:raise ValueError('unclean archive')
        if not (isinstance(threads,int)and 1<=threads<=64):raise ValueError('invalid threads')
        self.threads=threads
        self.model_root=learners.weights(0).parent if model_root is None else Path(model_root)
        self.models={}
        with threadpool_limits(limits=1):
            d=c.read(c.pin(root/'library.npz',self.h['library']))
            if {k:c.sig(v)for k,v in d.items()}!=self.h['fields']:raise IOError('wrong library')
            self.eligible=d['eligible'];self.reassign=d['placement'];self.exposure=d['assay'][5]
            self.sc=census.Scanner()
            info=self.sc.bind(d,census.bank(d['address']),threads)
            assert info.stats['assignment']==self.h['assignment']
            self.blocked=d['primary']
            self.bank,stats=gp.kernels(d)
            for name in ('biology','panel','matched','reassigned','union','null_union'):
                assert self.h['static'][name]==c.sig(self.bank[gp.ARMS.index(name)])
    def authorize(self,fp,clear):
        if not isinstance(fp,np.ndarray)or fp.ndim!=3 or fp.shape[1:]!=(5,256)or fp.dtype!=np.uint8:
            raise ValueError('packed five-channel fingerprints required')
        if not isinstance(clear,np.ndarray) or clear.shape!=(len(fp),) or clear.dtype!=np.bool_:
            raise ValueError('per-molecule identity permission missing')
        primary=digestfp(np.ascontiguousarray(fp[:,0]))
        index=np.searchsorted(self.blocked,primary).clip(0,len(self.blocked)-1)
        return clear&(self.blocked[index]!=primary)&(fp[:,0].sum(1)>0)
    def _models(self,k):
        if k not in range(4):raise ValueError('unknown role')
        if k not in self.models:
            path=self.model_root/f'role{k}'
            self.models[k]={key:lgb.Booster(model_file=str(c.pin(path/(key+'.txt'),self.h['models'][str(k)][key])))for key in learners.SCHEMA}
        return self.models[k]
    def _features(self,fp):
        values=self.sc.predict(np.ascontiguousarray(fp),self.threads)
        cur=np.ascontiguousarray(values.transpose(0,2,1,3),dtype='f2')
        gpvalues=gp.evaluate(self.bank,cur)
        return cur,gpvalues
    def offer(self,fp,clear,*,native=None,role='mean',rank=True,batch=12):
        """Valid rows only; returned addresses are input positions, never molecule IDs."""
        if not(1<=batch<=64):raise ValueError('batch')
        use=self.authorize(fp,clear)
        r=np.flatnonzero(use)
        mapping=None
        if native is not None:
            if native.shape!=(len(fp),72) or not np.issubdtype(native.dtype,np.integer):
                raise ValueError('native slate axis')
            if native.min(initial=-1)<-1 or native.max(initial=-1)>=c.T:raise ValueError('catalogue axis')
            inv=np.full(c.T+1,-1,'i2');inv[self.eligible]=np.arange(c.S)
            mapping=inv[native[r]]
            c.eq(mapping>=0,native[r]>=0)
        elif not rank:raise ValueError('no requested outputs')
        if isinstance(role,str):
            if role!='mean':raise ValueError('unknown strategy')
            fold=None
        else:
            fold=np.broadcast_to(np.asarray(role),(len(fp),))[r]
            if fold.dtype.kind not in 'iu' or not np.isin(fold,[0,1,2,3]).all():raise ValueError('role')
        if rank:score=np.empty((len(r),c.S,len(policy.NAMES)),'f')
        else:score=None
        if mapping is not None:panel=np.zeros((len(r),72,46),'f2')
        else:panel=None
        with threadpool_limits(limits=1,user_api='blas'):
            for i in range(0,len(r),batch):
                sl=slice(i,i+batch)
                cur,values=self._features(fp[r[sl]])
                if rank:
                    if fold is None:
                        stages=[learners.predict(self._models(k),cur,values,self.threads)for k in range(4)]
                        raw=np.mean(stages,axis=0,dtype='f')
                    else:
                        raw=np.empty((len(cur),c.S,len(learners.SCHEMA)),'f')
                        for k in np.unique(fold[sl]):
                            take=fold[sl]==k
                            raw[take]=learners.predict(self._models(int(k)),cur[take],values[take],self.threads)
                    score[sl]=graph(raw.astype('f2'))
                if mapping is not None:
                    j=mapping[sl]
                    ix=(np.arange(len(cur))[:,None],j.clip(0))
                    u=support.inputs(cur[ix],values[ix]);u[j<0]=0.
                    panel[sl]=u
        return NS(use=use,positions=r,raw=score,context=panel,ids=mapping,
                   eligible=self.eligible,names=policy.NAMES)
    def apply(self,z,native,utility,current):
        """No changes at withheld positions."""
        base={k:current.copy()for k in policy.rules()}
        if len(z.positions):
            idx=z.positions
            if z.raw is None or len(z.use)!=len(current):raise ValueError('inconsistent packet')
            inv=np.full(c.T,-1,'i2');inv[self.eligible]=np.arange(c.S)
            lead=inv[current[idx]]
            if np.min(lead)<0:raise ValueError('target outside historical catalogue')
            # As in the registered panel, admit from the union of each top 14.
            # This matters if an optional sign-based cost reorders lower candidates.
            m=np.zeros((len(idx),c.S),bool)
            q=np.arange(len(idx))[:,None]
            top=np.argsort(-z.raw,axis=1,kind='stable')[:,:14]
            m[q,top.reshape(len(idx),-1)]=True
            m[q,lead]=False
            count=m.sum(1);off=np.r_[0,np.cumsum(count)]
            rr,tt=np.nonzero(m)
            ids=np.full((len(idx),10+count.max()),-1,'i2')
            ids[:,:10]=lead
            ids[rr,10+np.arange(len(rr))-off[rr]]=tt
            raw=z.raw[q,ids.clip(0)]
            raw[ids<0]=0.
            val=policy.rerank(ids,raw,native[idx],utility[idx],current[idx],self.eligible)
            for name in base:base[name][idx]=val[name]
        return base
