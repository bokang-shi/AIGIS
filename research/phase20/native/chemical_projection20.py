"""Rebuilt molecular comparators using only explicitly requested input columns.

The caller is responsible for upstream historical and calibration-identity
clearance. This function also rejects a shared primary fingerprint. The
direct arm accepts just the direct posterior plus the carrier columns.
"""
from types import SimpleNamespace
from pathlib import Path
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import numpy as np
import chemical_measure20 as kernel
import chemical_axes20 as axes
import error_panel20 as surface
from error_live20 import select,note,core,s
from tail_score20 import demand,sha
SUPPORT='89f890930bbf2db2d5b65d90b15e33a571051aec6843cf80b54de07decb1fa32'
COLS=core.coordinates('assigned')
WIDTH=len(COLS)


class Bench:
    def __init__(self,models,coefficients,signature,*,threads=6,role='mean',arms=('direct',)):
        demand(len(arms)>0 and len(set(arms))==len(arms) and set(arms)<=set(axes.AXES)
               and (role=='mean' or type(role)==int and 0<=role<4)
               and type(threads)==int and 0<threads<=20,'Incompatible options')
        self.threads=threads
        self.arms=tuple(arms)
        self.role=role
        self.kernel=kernel.Basis(threads)
        models=Path(models)
        coefficients=Path(coefficients)
        info=note(models/'manifest.json',signature)
        training=note(coefficients/'manifest.json',SUPPORT)
        demand(training['algorithm']==sha(kernel.__file__)and training['width']==s.SIZE and
               training['kernel']==kernel.FILE and info['meta']==sha(axes.__file__)and
               info['plan']==sha(axes.PLAN)and not info['labels']and info['trained'] and
               set(info['schema'])==set(axes.AXES),'Input mismatch')
        self.parameters={}
        self.files=[]
        primary=[]
        for pair in kernel.PAIRS:
            if role!='mean'and role not in pair:continue
            key=kernel.tag(pair)
            path=coefficients/(key+'.npz')
            pin=training['files'][key]
            demand(sha(path)==pin,'Invalid support bank')
            with np.load(path,allow_pickle=False)as f:
                primary.append(self.kernel.pack(f['fp']).keys)
            self.files.append((path,pin))
        self.primary=np.unique(np.concatenate(primary))
        for arm in arms:
            entries=[]
            for k in range(4) if role=='mean'else (role,):
                here=models/arm/f'group{k}'
                item=info['models'][arm][str(k)]
                file=here/'assigned.txt'
                evidence=here/'frequency.npz'
                demand(axes.AXES[arm]==info['schema'][arm]['code']
                       and sha(file)==item['model'] and sha(evidence)==item['frequency'],
                       'Incorrect feature registry')
                with np.load(evidence,allow_pickle=False)as z:
                    reference=s.References(z['count'],375419+k)
                entries.append((reference,lgb.Booster(model_file=str(file))))
            self.parameters[arm]=entries

    def block(self,fp):
        return np.isin(self.kernel.pack(fp).keys,self.primary)

    def rank(self,fp,axis,head,names,posterior):
        demand(len(fp)>0 and len(fp)==len(posterior)and axis.shape==(s.SIZE,)and
               np.all(np.diff(axis)>0)and axis[0]>=0 and axis[-1]<2637 and not self.block(fp).any(),
               'Missing or unapproved chemistry')
        with threadpool_limits(self.threads,user_api='blas'):
            y,prior=kernel.mean(self.kernel,fp,self.files)
        scores={};offers={};orders={}
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for arm in self.arms:
                values=scores[arm]=np.zeros((len(fp),WIDTH),'f8')
                target=offers[arm]=np.empty((len(fp),WIDTH),'i2')
                for lo in range(0,len(fp),s.BATCH):
                    sl=slice(lo,lo+s.BATCH)
                    z=axes.project({name:col[sl]for name,col in head.items()},names,posterior[sl],arm)
                    first=s.prepared(z)
                    bank=core.expansion(first.ids,y[sl],prior)
                    target[sl]=axis[bank.ids[:,COLS]]
                    local=surface.surface(z,bank.ids)
                    for reference,model in self.parameters[arm]:
                        empirical=reference.project(local)
                        joined=np.concatenate((local.values,empirical),axis=-1,dtype='f2')
                        matrix=core.design(joined[:,COLS],bank.static[:,COLS],bank.activity[:,COLS],'assigned')
                        data=np.ascontiguousarray(matrix.reshape(-1,matrix.shape[-1]),dtype='f')
                        margins=model.predict(data,raw_score=True,num_threads=self.threads)
                        values[sl]+=margins.reshape(len(z),WIDTH)
                values/=len(self.parameters[arm])
                demand(np.isfinite(values).all()and (np.diff(np.sort(target),axis=1)>0).all(),'Invalid ranking')
                for depth in (s.WIDTH,WIDTH):
                    take=select(values[:,:depth])
                    key=arm if depth==WIDTH else arm+'96'
                    orders[key]=np.take_along_axis(target,take,axis=1)
        return SimpleNamespace(orders=orders,offers=offers,logits=scores)
