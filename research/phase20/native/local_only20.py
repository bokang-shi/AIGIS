"""Historical chemistry and role-omitted direct models, without graph projection.

A strict ablation. The returned single posterior channel is 'direct'. A caller
must clear raw and neutral identifiers against all applicable reference sets.
"""
from pathlib import Path
import os,json
from types import SimpleNamespace as Box
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from tail_score20 import demand,sig
import posterior_one20 as base

FIELDS=('address','ptr','target','roles','primary','eligible')


class Direct:
    def __init__(self,threads):
        demand(type(threads)==int and 1<=threads<=24,'Invalid threads')
        root=Path(os.environ['XX'])
        self.threads=threads
        self.api=base.load()
        where=root/base.HOME
        details=json.loads(base.pin(where/'index.json',base.MODEL).read_text())
        api=self.api
        self.module,features,self.generator=api.bind(root/'releases')
        demand(details['runner']==api.io.sha(api.__file__) and details['operator']==api.operator()
            and details['history']==api.HISTORY and details['posterior']==api.POSTERIOR
            and details['bank']==api.BASIS,'Changed history model')
        self.keys=self.generator.FIELDS
        demand(self.keys==FIELDS,'Unexpected dependencies')
        self.axis=np.asarray(details['axis'],'i2')
        self.models={}
        for k in range(4):
            for arm in api.KINDS:
                for output in api.MEMBERS:
                    tag=f'{k}_{arm}_{output}'
                    self.models[k,arm,output]=lgb.Booster(model_file=str(
                        base.pin(where/(tag+'.txt'),details['weights'][tag])))
        self.features=features
        profile=self.module
        c=profile.c
        here=profile.gallery.LIVE
        store=c.note(here/'manifest.json',profile.BASIS)
        demand(not store['includes_queries']and not store['includes_labels'] and
            store['deployment_source']==c.code(store['deployment_source']),'Unexpected reference')
        # Request just these six arrays, never the relation, exposure or permutation fields.
        src=c.read(c.pin(here/'library.npz',store['library']),*FIELDS)
        demand(tuple(src)==FIELDS and all(sig(v)==store['fields'][key]for key,v in src.items()),
               'Unsigned evidence')
        np.testing.assert_array_equal(self.axis,src['eligible'])
        self.blocked=src['primary']
        census=profile.gallery.census
        self.sc=census.Scanner()
        evidence=self.sc.bind(src,census.bank(src['address']),threads)
        demand(evidence.stats['assignment']==store['assignment'] and len(self.sc.z)==953394,
               'Changed exposure scope')
        self.eligible=self.axis
        self.model=profile.Posterior(api.POSTERIOR,scanner=self,threads=threads)
        np.testing.assert_array_equal(self.eligible,self.model.eligible)
        demand(profile.dual.ARMS['direct']==(0,'','active'),'Graph not disabled')

    def predict(self,words,clear,*,role='mean',batch=24):
        demand(role in ('mean',0,1,2,3) and 0<batch<=48,'Invalid role')
        fp=self.generator.chemistry(words)
        raw,neutral=self.api.aliases.keys(words,fp)
        ok=self.module.gallery.Gallery.authorize(self,fp,clear)
        _,use,_=self.api.aliases.canonical(raw,neutral,fp,ok)
        demand(not np.any(use&~ok),'Permission widened')
        pos=np.flatnonzero(use)
        model=self.model
        profile=self.module
        out=Box(use=use,positions=pos,axis=self.axis,fp=fp[pos],raw=raw[pos],neutral=neutral[pos],
                posterior=np.empty((len(pos),len(self.axis),1),'f'),names=('direct',),head={})
        keys=range(4)if role=='mean'else(role,)
        with threadpool_limits(1,user_api='blas'):
            for lo in range(0,len(pos),batch):
                sl=slice(lo,lo+batch)
                t=np.ascontiguousarray(out.fp[sl])
                local=model.carrier.project(t,self.threads).astype('f2')
                vals=np.ascontiguousarray(self.sc.predict(t,self.threads).transpose(0,2,1,3),dtype='f2')
                head=self.api.Forecasts.score(self,vals,role)
                for tag,data in head.items():
                    if tag not in out.head:out.head[tag]=np.empty((len(pos),len(self.axis)),'f')
                    out.head[tag][sl]=data
                # No GP or transfer arrays are constructed or passed through.
                design=profile.dual.design('direct',profile.wave.basis(vals),None,local,None)
                estimates=[]
                for k in keys:
                    pred=model.get(k,'direct').predict(design.reshape(-1,design.shape[-1]),
                                     raw_score=True,num_threads=self.threads)
                    estimates.append(pred.reshape(design.shape[:2]).astype('f'))
                out.posterior[sl,:,0]=np.mean(estimates,axis=0,dtype='f').astype('f2').astype('f')
        demand(np.isfinite(out.posterior).all(),'Unexpected molecular output')
        return out
