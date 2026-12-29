"""Independent calibration using frozen molecular error coefficients.

The caller screens aliases against all applicable historical sources before
submitting chemistry. No benchmark or assay tables are required by the API.
Use a fresh Python process for this service.
"""
from pathlib import Path
from types import SimpleNamespace as Result
import json
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import posterior_one20 as base
import tail_score20 as s
from tail_score20 import sig,sha,demand
import error_scalar20 as core
import error_panel20 as surface

BACKEND='4c861de85f2825ff761b5e15d5c080ae88a4853b098947d3a7a2e0c1ac0ef78b'
BASE_PATCH='526b85ba38eda6402cdd3f699122de2d0bf48db81d260a668919319dc76467f4'
RANKERS=('rate','assigned','rotated','count')
ORDERS=RANKERS+('assigned96','rotated96','count96')


def note(f,digest):
    demand(sha(f)==digest,'Unverified model manifest')
    return json.loads(f.read_text())


def select(orders):
    return np.argsort(-orders,axis=1,kind='stable')[:,:10]


class Calibrator:
    def __init__(self,models,coefficients,frequency,signature,threads=6,role='mean'):
        demand(type(threads)is int and 1<=threads<=20 and
              (role=='mean'or type(role)is int and 0<=role<4),'Unexpected role or resources')
        self.threads=threads
        self.role=role
        root=Path(models)
        info=note(root/'manifest.json',signature)
        demand(sha(core.__file__)==info['features']and sha(surface.__file__)==info['surface']and
           sha(s.__file__)==BASE_PATCH and tuple(info['mode'])==RANKERS and info['omissions']==4,
           'Wrong algorithm')
        ref=note(Path(frequency)/'manifest.json',info['history'])
        demand(not ref['legacy_inputs']and not ref['sender'],'Invalid frequencies')
        self.members={}
        weights=None
        stats=None
        for k in range(4)if role=='mean'else(role,):
            binds=info['models'][str(k)]
            item=ref['fitted'][str(k)]
            chem=Path(coefficients)/f'chemistry{k}.npz'
            hist=Path(frequency)/f'group{k}'/'frequency.npz'
            demand(sha(chem)==binds['coefficients']and sha(hist)==item['frequency'],'Changed calibration')
            with np.load(hist,allow_pickle=False)as z:
                fitted=s.References(z['count'],ref['reference_seed']+k)
            with np.load(chem,allow_pickle=False)as f:
                model=f['model']
                moments=f['moments']
            demand(model.shape==(core.DIM+1,s.SIZE,core.OUTPUTS,2)and
                   moments.shape==(s.SIZE,core.OUTPUTS,2)and model.dtype==np.float32 and
                   fitted.n==item['n']and np.isfinite(model).all()and np.isfinite(moments).all(),
                   'Bad parameters')
            if weights is None:
                weights=model.copy()
                stats=moments.copy()
            else:
                weights+=model
                stats+=moments
            heads={}
            for name in RANKERS:
                file=root/f'group{k}'/(name+'.txt')
                demand(sha(file)==binds['models'][name],'Incorrect model')
                heads[name]=lgb.Booster(model_file=str(file))
            self.members[k]=(fitted,heads)
        self.models=weights/np.float32(len(self.members))
        self.moments=stats/np.float32(len(self.members))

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
        return axis[framed.ids].astype('i2'),lists

    def rank(self,fp,axis,head,names,posterior):
        demand(len(fp)>0 and len(fp)==len(posterior)and tuple(names)==s.RAW and
              axis.shape==(s.SIZE,)and np.all(np.diff(axis)>0)and axis.min()>=0 and axis.max()<2637,
              'Incompatible receptor measurements')
        x=core.project(fp)
        candidates=np.empty((len(fp),s.WIDTH+core.BONUS),'i2')
        answers={k:np.empty((len(fp),10),'i2')for k in ORDERS}
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for lo in range(0,len(fp),s.BATCH):
                ix=slice(lo,lo+s.BATCH)
                inputs=s.aligned({k:z[ix]for k,z in head.items()},names,posterior[ix])
                candidates[ix],group=self.block(x[ix],inputs,axis)
                for mode in ORDERS:answers[mode][ix]=group[mode]
        demand(all((np.diff(np.sort(v),axis=1)>0).all()for v in answers.values()),'Duplicate receptor')
        return Result(candidates=candidates,orders=answers,axis=axis)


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
            output=Result(axis=result.axis,orders={},candidates=np.empty((0,s.WIDTH+core.BONUS),'i2'))
        output.positions=result.positions
        output.use=result.use
        return output

