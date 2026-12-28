"""Earlier-only 2,117-target model. Use one service per initialized CPU worker.

Pass every raw expression through an independent registration check including
raw and neutral identity aliases first. A false clearance rejects the batch.
No ensemble member consumes information about another incoming molecule.
"""
from pathlib import Path
from types import SimpleNamespace as Result
import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit,softmax
from threadpoolctl import threadpool_limits
import early_kernel20 as core
from early_kernel20 import require,sha,PROFILES,TARGETS

ORDER=('direct','protein','scrambled','consensus','relocated','panel')
EXTRA=('product','biology','shuffled','separate','permuted_biology')
COLUMNS=PROFILES+EXTRA
REFERENCE='78b8a9e17be6b3e11a9f2b224e112d61ee7f045e2174209f074017d67e6e45a4'
FIT='4f74c9472a1fa8097dee74285aee5b7829ecc984f38231132d8655e2d8c23aa5'
PLAN='0237e533aab04712842d2bdbe11337fcb0668dec90180c6cd4f932c19e14c276'


def normalize(x):
    y=x.sum(axis=1,keepdims=True,dtype=np.float64)
    require((y>0.).all()and np.isfinite(y).all(),'Invalid distribution')
    return (x/y).astype('f')


def ranks(values,head,axis,k=10):
    require(tuple(values)==PROFILES and all(x.shape==values['direct'].shape for x in values.values())
            and all(np.isfinite(x).all()for x in values.values()),'Incomplete posterior')
    u={name:normalize(expit(x))for name,x in values.items()}
    u['product']=normalize(expit(values['exposure'])*expit(values['conditional']))
    active=softmax(head['assigned_list'].astype('f8'),axis=1).astype('f')
    control=softmax(head['permuted_list'].astype('f8'),axis=1).astype('f')
    u['biology']=(active+u['protein'])*.5
    u['shuffled']=(active+u['scrambled'])*.5
    u['separate']=(active+u['direct'])*.5
    u['permuted_biology']=(control+u['protein'])*.5
    require(tuple(u)==COLUMNS,'Different controls')
    return {name:axis[np.argsort(-score,axis=1,kind='stable')[:,:k]]for name,score in u.items()}


class Earlier:
    def __init__(self,history,models,signature,threads=4):
        require(1<=threads<=32 and type(threads)is int,'Specify CPU worker count')
        m=Path(models)/'manifest.json'
        require(sha(m)==signature,'Unexpected signed model')
        notes=json.loads(m.read_text())
        require(notes['early']==core.REGISTERED and notes['solvers']==core.SOLVERS and
            notes['source']==sha(core.__file__)and notes['earlier_source']==core.EARLY and
            notes['plan']==PLAN and notes['fit']==FIT and notes['build']==REFERENCE and
            notes['axis']=='earlier'and not notes['legacy_inputs'] and not notes['all_development'],
            'Unknown chemistry or learned roles')
        self.operator=core.Historical(history,threads)
        self.engine=e=self.operator.engine
        self.threads=threads
        self.axis=self.operator.eligible
        verify=self.operator.record
        require(notes['eligible']==e.c.sig(self.axis) and notes['kernel']==e.w.BIOLOGY
                and all(notes[n]==verify[n]for n in ['primary','controls','assignment']),
                'Compounds, anchor evidence or receptor axis changed')
        self.models={}
        self.prior={}
        for k in range(4):
            self.prior[k]=e.original.Role(Path(history),core.REGISTERED,k,threads)
            e.c.eq(self.prior[k].eligible,self.axis)
            expected=notes['roles'][str(k)]
            require(set(expected)==set(PROFILES),'Missing role programs')
            self.models[k]={}
            for arm in PROFILES:
                f=Path(models)/f'group{k}'/(arm+'.txt')
                require(sha(f)==expected[arm],'Unexpected model coefficients')
                self.models[k][arm]=lgb.Booster(model_file=str(f))

    def _scores(self,x,d,roles):
        base=core.chemistry_channels(x)
        scores={}
        for arm in PROFILES:
            design=core.design(self.engine,arm,base,d)
            inputs=design.reshape(-1,design.shape[-1])
            vals=[self.models[k][arm].predict(inputs,raw_score=True,num_threads=self.threads)
                  .astype('f').reshape(len(x),TARGETS)for k in roles]
            scores[arm]=vals[0]if len(vals)==1 else np.mean(vals,axis=0,dtype=np.float64).astype('f')
        if len(roles)==1:
            head=self.prior[roles[0]].logits(x)
        else:
            all_scores=[self.prior[k].logits(x)for k in roles]
            head={key:np.mean([z[key]for z in all_scores],axis=0)for key in all_scores[0]}
        return scores,head

    def submit(self,expressions,clear,*,role='mean',batch=24,top=10):
        require(role=='mean' or (type(role)is int and role in range(4)),'Invalid role')
        require(type(batch)is int and 1<=batch<=64 and type(top)is int and 1<=top<=TARGETS,
                'Set a supported batch size and rank budget')
        fp=self.engine.original.representation(expressions)
        require(len(fp)>0 and self.operator.registration.permitted(fp,clear).all(),
                'Unapproved incoming structures')
        roles=tuple(range(4))if role=='mean'else(role,)
        blocks=[]
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for lo in range(0,len(fp),batch):
                sl=slice(lo,lo+batch)
                x=self.operator.registration.scan(fp[sl],clear[sl])
                dense=self.operator.fields(x,fp[sl])
                values,head=self._scores(x,dense,roles)
                order=ranks(values,head,self.axis,k=top)
                raw=self.engine.original.CarrierScores.decide(x,head)
                primary={name:self.axis[np.argsort(-z,axis=1,kind='stable')[:,:top]]for name,z in raw.items()}
                posterior=np.stack([values[name]for name in ORDER],axis=-1)
                blocks.append((order,head,primary,posterior))
        def merge(j):
            return {key:np.concatenate([b[j][key]for b in blocks])for key in blocks[0][j]}
        return Result(fp=fp,eligible=self.axis,role=role,orders=merge(0),head=merge(1),
                    carrier=merge(2),posterior=np.concatenate([b[3]for b in blocks]),names=ORDER)
