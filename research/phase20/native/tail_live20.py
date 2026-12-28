"""Apply fixed calibration functions to one or more independently cleared structures.

Use this in an isolated inference process. No nomination, benchmark address,
assay label, library membership or refitting call is available to the predictor.
"""
from pathlib import Path
from types import SimpleNamespace as Result
import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit
from threadpoolctl import threadpool_limits
import tail_score20 as s
from tail_score20 import demand,sha,sig
import posterior_one20 as base

BACKEND='4c861de85f2825ff761b5e15d5c080ae88a4853b098947d3a7a2e0c1ac0ef78b'
METHODS=('single','competition','rarity','rotated','active','exposure','conditional')
ORDERS=METHODS+('product','protein')


def read(file,signature):
    demand(sha(file)==signature,'Different signed '+file.name)
    return json.loads(file.read_text())


class Background:
    """The empirical distributions are frozen once per omission before deployment."""
    def __init__(self,path,signature,threads=4,role='mean'):
        demand(__debug__ and (role=='mean'or type(role)is int and 0<=role<4)and
            type(threads)is int and 1<=threads<=20,'Unsupported worker configuration')
        self.threads=threads
        self.role=role
        self.location=Path(path)
        self.manifest=read(self.location/'manifest.json',signature)
        card=self.manifest
        demand((card['features'],card['width'],card['targets'],card['folds'])==
            (sha(s.__file__),s.WIDTH,s.SIZE,4)and tuple(card['models'])==METHODS and
            not card['sender']and not card['legacy_inputs'],'Incompatible calibration model')
        self.ready={}
        for k in range(4)if role=='mean'else(role,):
            item=card['fitted'][str(k)]
            root=self.location/f'group{k}'
            with (root/'frequency.npz').open('rb')as handle:
                demand(sha(handle.name)==item['frequency'],'Reference differs')
                with np.load(handle,allow_pickle=False)as z:
                    ref=s.References(z['count'],card['reference_seed']+k)
            demand(ref.n==item['n'] and sig(ref.assignment)==item['shuffled'],
                   'Background assignment changed')
            models={}
            for name in METHODS:
                f=root/(name+'.txt')
                demand(sha(f)==item['models'][name],'Calibration model changed')
                models[name]=lgb.Booster(model_file=str(f),params={'num_threads':threads})
            self.ready[k]=(ref,models)

    def _predict(self,frame):
        n=len(frame.ids)
        values={name:np.zeros(frame.ids.shape,dtype='f8')for name in METHODS}
        for ref,models in self.ready.values():
            contexts=np.stack([ref.project(frame),ref.project(frame,shuffle=True)],axis=2)
            for name in METHODS:
                x=s.combine(frame.values,contexts,name,frame.basic)
                inputs=np.ascontiguousarray(x.reshape(-1,x.shape[-1]),dtype='f')
                demand(models[name].num_feature()==x.shape[-1],'Column mismatch')
                score=models[name].predict(inputs,raw_score=True,num_threads=self.threads)
                demand(np.isfinite(score).all(),'Nonfinite calibration score')
                values[name]+=score.reshape(n,s.WIDTH)
        for key in METHODS:values[key]/=len(self.ready)
        # Multiplication is on the probability scale. Overall response and
        # conditional sign are separate observations, with unknowns unjudged.
        values['product']=expit(values['exposure'])*expit(values['conditional'])
        return values

    def rank(self,axis,head,names,posterior):
        n=len(posterior)
        demand(tuple(names)==s.RAW and len(axis)==s.SIZE and np.all(np.diff(axis)>0)
               and axis.min()>=0 and axis.max()<2637 and n>0,'Molecular inputs changed')
        candidates=np.empty((n,s.WIDTH),'i2')
        orders={k:np.empty((n,10),'i2') for k in ORDERS}
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for lo in range(0,n,s.BATCH):
                ix=slice(lo,lo+s.BATCH)
                inputs=s.aligned({k:h[ix]for k,h in head.items()},names,posterior[ix])
                frame=s.prepared(inputs)
                values=self._predict(frame)
                ids=axis[frame.ids]
                candidates[ix]=ids
                for name,x in values.items():
                    select=np.argsort(-x,axis=1,kind='stable')[:,:10]
                    orders[name][ix]=np.take_along_axis(ids,select,axis=1)
                # Reproduce the earlier protein competitor independently of
                # proposal discretization, including ties in the archived storage.
                m=expit(posterior[ix,:,list(names).index('protein')].astype('f'))
                scores=(m/m.sum(1,dtype='f8',keepdims=True)).astype('f')
                orders['protein'][ix]=axis[np.argsort(-scores,axis=1,kind='stable')[:,:10]]
        demand(np.all(np.diff(np.sort(candidates,axis=1),axis=1)>0)and all(
          np.all(np.diff(np.sort(v,axis=1),axis=1)>0)for v in orders.values()),'Repeated receptors')
        return Result(axis=axis,candidates=candidates,orders=orders)


class Independent:
    """Use a verified alias screen covering the whole historical bank.

    Expressions with clear=False remain invisible to the model. The historical
    primary fingerprint registry may veto an additional identity.
    """
    def __init__(self,models,signature,threads=4,role='mean'):
        demand(sha(base.__file__)==BACKEND,'Different molecular engine')
        self.background=Background(models,signature,threads=threads,role=role)
        self.core=base.Independent(threads=threads,role=role)

    def predict(self,smiles,clear,*,batch=16):
        flag=np.asarray(clear)
        demand(flag.dtype==np.bool_ and flag.shape==(len(smiles),),'Missing clearance information')
        f=self.core.engine.from_strings(smiles,flag,batch=batch,role=self.core.role)
        demand(not np.any(f.use&~flag),'Earlier rejection overridden')
        if len(f.positions):
            answer=self.background.rank(f.axis,f.head,f.names,f.posterior)
        else:
            answer=Result(axis=f.axis,candidates=np.empty((0,s.WIDTH),'i2'),orders={})
        answer.positions=f.positions
        answer.use=f.use
        return answer

