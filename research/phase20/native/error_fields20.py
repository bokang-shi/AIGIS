"""Frozen Independent placements and their own-query, pre-sigmoid margins.

Mean uses the arithmetic mean of raw tree margins. Every receiver role uses
the unmodified tree margin. Within a policy, the corresponding ordered
offers break ties stably. A missing offer has no measured response.
"""
from types import SimpleNamespace as Result
from threadpoolctl import threadpool_limits
import numpy as np
import error_live20 as live
from error_live20 import (core, surface, s, sha, demand, RANKERS, ORDERS,
                           select, base, BACKEND)


class Calibrator(live.Calibrator):

    def block(self,f,x,axis):
        framed=surface.prepare(x,f,self.models,self.moments,None)
        outputs={k:np.zeros((len(x),len(core.coordinates(k))),'f8')for k in RANKERS}
        for ref,models in self.members.values():
            mass=ref.project(framed.direct)
            frame=np.concatenate((framed.direct.values,mass),axis=2,dtype='f2')
            for arm,predictor in models.items():
                sel=core.coordinates(arm)
                raw=core.design(frame[:,sel],framed.static[:,sel],framed.activity[:,sel],arm)
                matrix=np.ascontiguousarray(raw.reshape(-1,raw.shape[-1]),dtype='f')
                demand(predictor.num_feature()==matrix.shape[-1],'Feature count')
                score=predictor.predict(matrix,num_threads=self.threads,raw_score=True)
                demand(np.isfinite(score).all(),'Nonfinite ranking')
                outputs[arm]+=score.reshape(len(x),len(sel))
        lists={}
        for arm,values in outputs.items():
            cols=core.coordinates(arm)
            ids=axis[framed.ids[:,cols]]
            lists[arm]=np.take_along_axis(ids,select(values),axis=1)
            if arm!='rate':
                lists[arm+'96']=np.take_along_axis(ids,select(values[:,:s.WIDTH]),axis=1)
        return axis[framed.ids].astype('i2'),lists,{k:v/len(self.members)for k,v in outputs.items()}

    def rank(self,fp,axis,head,names,posterior):
        demand(len(fp)>0 and len(fp)==len(posterior)and tuple(names)==s.RAW and
              axis.shape==(s.SIZE,)and np.all(np.diff(axis)>0)and axis.min()>=0 and axis.max()<2637,
              'Incompatible receptor measurements')
        x=core.project(fp)
        candidates=np.empty((len(fp),s.WIDTH+core.BONUS),'i2')
        logits={k:np.empty((len(fp),len(core.coordinates(k))),'f8')for k in RANKERS}
        answers={k:np.empty((len(fp),10),'i2')for k in ORDERS}
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for lo in range(0,len(fp),s.BATCH):
                ix=slice(lo,lo+s.BATCH)
                inputs=s.aligned({k:z[ix]for k,z in head.items()},names,posterior[ix])
                candidates[ix],group,fields=self.block(x[ix],inputs,axis)
                for mode in RANKERS:logits[mode][ix]=fields[mode]
                for mode in ORDERS:answers[mode][ix]=group[mode]
        demand(all((np.diff(np.sort(v),axis=1)>0).all()for v in answers.values()),'Duplicate receptor')
        return Result(candidates=candidates,orders=answers,axis=axis,logits=logits,offers={k:candidates[:,core.coordinates(k)] for k in RANKERS})


class Independent:
    """One-argument chemistry with mandatory caller-supplied eligibility, no peer vote."""
    def __init__(self,models,coefficients,frequency,signature,threads=6,role='mean'):
        demand(sha(base.__file__)==BACKEND,'Different molecular engine')
        self.c=Calibrator(models,coefficients,frequency,signature,threads,role)
        self.api=base.Independent(threads=threads,role=role)

    def predict(self,smiles,clear,*,batch=16):
        flag=np.asarray(clear)
        demand(flag.dtype==np.bool_ and flag.shape==(len(smiles),),'No clearance')
        result=self.api.engine.from_strings(smiles,flag,role=self.c.role,batch=batch)
        demand(not np.any(result.use&~flag),'Forbidden input')
        if len(result.positions):
            output=self.c.rank(result.fp,result.axis,result.head,result.names,result.posterior)
        else:
            output=Result(axis=result.axis,orders={},logits={},offers={},candidates=np.empty((0,s.WIDTH+core.BONUS),'i2'))
        output.positions=result.positions
        output.use=result.use
        return output

