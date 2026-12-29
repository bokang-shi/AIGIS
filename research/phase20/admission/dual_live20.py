"""Inference-only catalogue head for the two conditional models.

No stored query, prediction, identifier or assessed response is read. The
unaugmented direct variants omit biological transfer, while the corresponding
protein and mixed arms use the matched bank. All receive the caller's exact
five molecular views and the same historical alias guard.
"""
import sys,os
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import admit20 as c
import wave_live20 as gallery
import dual_train20 as dual
from dual_train20 import f,d,w,wave

BASIS='ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311'
HOME=c.MODEL/'dual_fit_A'
FILES=tuple(dict.fromkeys(dual.FILES+('arc_pack20.py','arc_policy20.py','wave_pack20.py',
   'wave_order20.py','wave_inputs20.py','wave_live20.py','dual_live20.py')))
class Posterior:
    def __init__(self,stamp,*,root=HOME,scanner=None,threads=1):
        self.root=Path(root);h=c.note(self.root/'serve.json',stamp)
        if h['source']!=c.code(FILES)or h['basis']!=BASIS or h['queries']or h['labels']:
            raise ValueError('Incompatible service')
        self.loader=gallery.Gallery(BASIS,threads=threads)if scanner is None else scanner
        self.carrier=d.Carrier(self.loader.sc)
        self.threads=self.loader.threads
        self.eligible=self.loader.eligible
        if h['targets']!=c.sig(self.eligible):raise ValueError('Catalogue mapping')
        self.digests=h['models'];self.models={}
    def get(self,k,name):
        if (k,name) not in self.models:
            path=self.root/f'fold{k}'/(name+'.txt')
            self.models[k,name]=lgb.Booster(model_file=str(c.pin(path,self.digests[str(k)][name])))
        return self.models[k,name]
    def offer(self,fp,clear,*,role='mean',modes=('direct','consensus','relocated','protein','scrambled'),batch=24):
        if not 1<=batch<=48 or not modes or not set(modes)<=set(dual.ARMS):raise ValueError('Invalid call')
        use=self.loader.authorize(fp,clear)
        pos=np.flatnonzero(use)
        fresh=isinstance(role,str)and role=='mean'
        if not fresh:
            role=np.broadcast_to(np.asarray(role),(len(fp),))[pos]
            if role.dtype.kind not in 'iu'or not np.isin(role,[0,1,2,3]).all():raise ValueError('role')
        out=np.full((len(pos),c.S,len(modes)),np.nan,'f')
        with threadpool_limits(limits=1,user_api='blas'):
            for j in range(0,len(pos),batch):
                sl=slice(j,j+batch)
                raw=fp[pos[sl]]
                local=self.carrier.project(raw,self.threads).astype('f2')
                x,g=self.loader._features(raw)
                z=f.terms(self.loader.bank,x,local)
                original=wave.basis(x)
                def predict(k,name,matrix):
                    return self.get(k,name).predict(matrix.reshape(-1,matrix.shape[2]),
                           raw_score=True,num_threads=self.threads).reshape(matrix.shape[:2]).astype('f')
                for i,name in enumerate(modes):
                    design=dual.design(name,original,g,local,z)
                    if fresh:
                        pred=[predict(k,name,design)for k in range(4)]
                        out[sl,:,i]=np.mean(pred,axis=0,dtype='f')
                    else:
                        for k in np.unique(role[sl]):
                            mask=role[sl]==k
                            out[sl,:,i][mask]=predict(int(k),name,design[mask])
        if not np.isfinite(out).all():raise ArithmeticError('Unscored column')
        return NS(raw=out.astype('f2').astype('f'),logit=out,positions=pos,use=use,eligible=self.eligible,names=tuple(modes))

