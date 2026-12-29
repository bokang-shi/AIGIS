"""Checked molecular kernel and low-memory scoring on CPU.

All model support is private chemistry from the development training groups.
The caller supplies an independently established raw and neutral alias mask.
The molecular backend and the kernel support can only narrow it.
"""
from pathlib import Path
from types import SimpleNamespace as Result
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import chemical_measure20 as method
from error_live20 import (core,surface,s,sha,sig,demand,RANKERS,ORDERS,
                          select,base,BACKEND,note,BASE_PATCH)


class Calibrator:
    def __init__(self,models,coefficients,frequency,signature,threads=6,role='mean'):
        demand(type(threads)is int and 1<=threads<=20 and
              (role=='mean' or type(role)is int and 0<=role<4),'Unexpected role or resources')
        self.threads=threads
        self.role=role
        root=Path(models)
        info=note(root/'manifest.json',signature)
        demand(sha(core.__file__)==info['features']and sha(surface.__file__)==info['surface']
            and sha(s.__file__)==BASE_PATCH and sha(method.__file__)==info['kernel']
            and tuple(info['mode'])==RANKERS and info['omissions']==4,'Wrong method')
        ref=note(Path(frequency)/'manifest.json',info['history'])
        demand(not ref['legacy_inputs']and not ref['sender'],'Invalid frequencies')
        self.members={}
        support_pin=info['models']['0']['coefficients']
        support=note(Path(coefficients)/'manifest.json',support_pin)
        demand(support['algorithm']==info['kernel']and support['kernel']==method.FILE and
            support['plan']==info['plan']and support['width']==s.SIZE,'Changed kernel')
        self.engine=method.Basis(threads)
        self.files=[]
        keys=[]
        for pair in method.PAIRS:
            if role!='mean'and role not in pair:continue
            key=method.tag(pair)
            path=Path(coefficients)/(key+'.npz')
            pin=support['files'][key]
            demand(sha(path)==pin,'Broken chemistry file')
            with np.load(path,allow_pickle=False)as fp:
                keys.append(self.engine.pack(fp['fp']).keys)
            self.files.append((path,pin))
        self.primary=np.unique(np.concatenate(keys))
        for k in range(4)if role=='mean'else(role,):
            binds=info['models'][str(k)]
            item=ref['fitted'][str(k)]
            hist=Path(frequency)/f'group{k}'/'frequency.npz'
            demand(binds['coefficients']==support_pin and sha(hist)==item['frequency'],
                   'Changed calibration')
            with np.load(hist,allow_pickle=False)as z:
                fitted=s.References(z['count'],ref['reference_seed']+k)
            demand(fitted.n==item['n'],'Unexpected training count')
            heads={}
            for name in RANKERS:
                file=root/f'group{k}'/(name+'.txt')
                demand(sha(file)==binds['models'][name],'Incorrect model')
                heads[name]=lgb.Booster(model_file=str(file))
            self.members[k]=(fitted,heads)

    def clear(self,fp):
        return ~np.isin(self.engine.pack(fp).keys,self.primary)

    def block(self,predicted,prior,x,axis):
        frame=s.prepared(x)
        framed=core.expansion(frame.ids,predicted,prior)
        framed.direct=surface.surface(x,framed.ids)
        np.testing.assert_array_equal(frame.values,framed.direct.values[:,:s.WIDTH])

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
        demand(self.clear(fp).all(),'Forbidden overlap')
        with threadpool_limits(self.threads,user_api='blas'):
            predicted,prior=method.mean(self.engine,fp,self.files)
        candidates=np.empty((len(fp),s.WIDTH+core.BONUS),'i2')
        logits={k:np.empty((len(fp),len(core.coordinates(k))),'f8')for k in RANKERS}
        answers={k:np.empty((len(fp),10),'i2')for k in ORDERS}
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for lo in range(0,len(fp),s.BATCH):
                ix=slice(lo,lo+s.BATCH)
                inputs=s.aligned({k:z[ix]for k,z in head.items()},names,posterior[ix])
                candidates[ix],group,fields=self.block(predicted[ix],prior,inputs,axis)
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
        passed=self.c.clear(result.fp)if len(result.positions)else np.empty(0,bool)
        if passed.any():
            heads={key:v[passed] for key,v in result.head.items()}
            output=self.c.rank(result.fp[passed],result.axis,heads,result.names,result.posterior[passed])
        else:
            output=Result(axis=result.axis,orders={},logits={},offers={},candidates=np.empty((0,s.WIDTH+core.BONUS),'i2'))
        output.positions=result.positions[passed]
        output.use=np.zeros_like(result.use)
        output.use[output.positions]=True
        return output

