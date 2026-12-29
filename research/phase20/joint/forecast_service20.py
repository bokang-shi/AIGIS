"""Role-omitted molecular and unlabelled library decisions for the Original target axis.

Requires the externally approved raw/neutral identity mask. A second, internal
primary-fingerprint check and transitive alias union can restrict it further.
There is no lookup of development addresses or truth at prediction.
"""
from pathlib import Path
from types import SimpleNamespace as Box
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import sys,os,json
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import conditional_control20 as controls
import library_graph19 as aliases
import roster20 as io

HISTORY='1aa580e113f2722d260bdd537c955e9a12737ab898a2d4d06119c7f884ee5c15'
PROFILE='14d443fa42f9d1fe4f0580b447886362e96df9895c0bc362dcd2571ae2e01b37'
POSTERIOR='092dcac353f0333c967d848ea274fbb09a0dcb3afda0dcb6d71ac3d00996b0df'
BASIS='ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311'
KINDS=('assigned','presence','reports','permuted')
MEMBERS=('list','sign')


def check(root,digest):
    folder=(Path(root)/digest[:16]).resolve()
    for line in io.pin(folder/'SHA256SUMS',digest).read_text().splitlines():
        key,relative=line.split('  ',1)
        path=(folder/relative).resolve()
        if not path.is_relative_to(folder):
            raise ValueError('A package asset is outside its registered path')
        io.pin(path,key)
    return folder


def operator():
    modules=(controls,controls.links,controls.links.search,controls.links.molecular,
             controls.links.molecular.live,aliases)
    files=[Path(m.__file__) for m in modules]
    files.extend(f.with_suffix('.cpp')for f in files[:3]if f.with_suffix('.cpp').exists())
    return {f.name:io.sha(f)for f in files}


def bind(releases):
    """Fail on a conflicting module before combining code in a worker."""
    history=check(releases,HISTORY)/'native'
    profile=check(releases,PROFILE)/'admission'
    for folder in (profile,history):
        for script in folder.glob('*.py'):
            old=sys.modules.get(script.stem)
            if old is not None and io.sha(old.__file__)!=io.sha(script):
                raise ImportError('Start an isolated worker for '+script.name)
    original=list(sys.path)
    try:
        sys.path[:0]=[str(profile),str(history)]
        import dual_live20 as posterior
        import carrier_features20 as features
        import carrier20 as generator
        for module,folder in ((posterior,profile),(features,history),(generator,history)):
            if io.sha(module.__file__)!=io.sha(folder/Path(module.__file__).name):
                raise ImportError('A different service implementation was already loaded')
        if posterior.BASIS!=BASIS or generator.BANK!=BASIS:
            raise ValueError('Incompatible historical banks')
        return posterior,features,generator
    finally:
        sys.path[:]=original


class Forecasts:
    """In-memory four-role ensemble or one explicitly omitted diagnostic role."""
    def __init__(self,home,digest,*,releases=None,threads=1):
        if not __debug__ or not isinstance(threads,int)or threads not in range(1,65):
            raise ValueError('Checked CPU operation requires 1 to 64 threads')
        self.home=Path(home)
        self.threads=threads
        registry=json.loads(io.pin(self.home/'index.json',digest).read_text())
        if registry['runner']!=io.sha(__file__) or registry['operator']!=operator():
            raise ValueError('An inference asset changed')
        if registry['history']!=HISTORY or registry['posterior']!=POSTERIOR or registry['bank']!=BASIS:
            raise ValueError('Unexpected historical service')
        self.axis=np.asarray(registry['axis'],'i2')
        if self.axis.shape!=(2117,) or not np.all(np.diff(self.axis)>0):
            raise ValueError('Invalid target axis')
        releases=Path(os.environ['XX'])/'releases' if releases is None else Path(releases)
        posterior,self.features,self.generator=bind(releases)
        self.models={}
        for k in range(4):
            for key in KINDS:
                for measure in MEMBERS:
                    name=f'{k}_{key}_{measure}'
                    path=io.pin(self.home/(name+'.txt'),registry['weights'][name])
                    self.models[k,key,measure]=lgb.Booster(model_file=str(path))
        with threadpool_limits(limits=1,user_api='blas'):
            self.dual=posterior.Posterior(POSTERIOR,threads=threads)
        np.testing.assert_array_equal(self.dual.eligible,self.axis)
        self.scanner=self.dual.loader

    def score(self,values,role):
        if values.dtype!=np.float16 or values.shape[1:]!=(2117,12,11):
            raise ValueError('Incorrect unlabelled carrier dimensions')
        if role not in ('mean',0,1,2,3):
            raise ValueError('Expected mean or a single omitted role')
        roles=range(4) if role=='mean'else (int(role),)
        results={}
        for name in KINDS:
            matrix=self.features.features(values,name).reshape(len(values)*2117,-1)
            for measure in MEMBERS:
                scores=[]
                for k in roles:
                    model=self.models[k,name,measure]
                    if model.num_feature()!=matrix.shape[1]:
                        raise ValueError('Wrong historical column count')
                    pred=model.predict(matrix,raw_score=True,num_threads=self.threads)
                    scores.append(pred.reshape(len(values),2117).astype('f'))
                results[name+'_'+measure]=np.mean(scores,axis=0,dtype='f8').astype('f')
            del matrix
        if not all(np.isfinite(f).all() for f in results.values()):
            raise ValueError('Invalid historical score')
        return results

    def offer(self,fp,raw,neutral,clear,*,role='mean',batch=16):
        if role not in ('mean',0,1,2,3):
            raise ValueError('Expected mean or a single omitted role')
        if not isinstance(batch,int)or batch not in range(1,49):
            raise ValueError('Expected a positive molecular batch size at most 48')
        if len(fp)==0 or any(v.shape!=(len(fp),) or v.dtype.kind not in 'SU'
                or not np.all(np.char.str_len(v)>0)for v in(raw,neutral)):
            raise ValueError('Exact connectivity and neutral keys are required')
        allowed=self.scanner.authorize(fp,clear)
        owner,use,representatives=aliases.canonical(raw,neutral,fp,allowed)
        if np.any(use&~allowed):
            raise ValueError('Invalid identity clearance')
        positions=np.flatnonzero(use)
        result=Box(use=use,positions=positions,owner=owner,representatives=representatives,
                  role=role,axis=self.axis,fp=fp[positions],raw=raw[positions],neutral=neutral[positions])
        if not len(positions):
            return result
        # Reuse Gallery's exact carrier sweep. Only the scoring matrix from an
        # unlabelled, authorized batch travels through the second readout.
        capture=Collect(self,role,positions,fp)
        with threadpool_limits(1,user_api='blas'):
            p=capture.project(fp,use,batch)
        np.testing.assert_array_equal(p.positions,positions)
        np.testing.assert_array_equal(p.eligible,self.axis)
        if capture.offset!=len(positions):
            raise ValueError('Incomplete molecular evidence')
        result.head=capture.head
        result.posterior=p.raw
        result.names=p.names
        return result

    def from_strings(self,smiles,clear,*,role='mean',batch=16):
        molecules=[smiles] if isinstance(smiles,str)else list(smiles)
        fp=self.generator.chemistry(molecules)
        raw,neutral=aliases.keys(molecules,fp)
        return self.offer(fp,raw,neutral,clear,role=role,batch=batch)


class Collect:
    """Per-call scanner proxy. The fitted loader and current process remain unchanged."""
    def __init__(self,source,role,positions,fp):
        import copy
        self.source=source
        self.role=role
        self.positions=positions
        self.fp=fp
        self.offset=0
        self.head={}
        # The posterior uses its existing feature generator and its own
        # measurement bank, with one local callback at a known layer.
        self.posterior=copy.copy(source.dual)
        self.posterior.loader=self

    def authorize(self,fp,clear):
        return self.source.scanner.authorize(fp,clear)

    @property
    def bank(self):
        return self.source.scanner.bank

    def _features(self,fp):
        sl=slice(self.offset,self.offset+len(fp))
        np.testing.assert_array_equal(fp,self.fp[self.positions[sl]])
        original,protein=self.source.scanner._features(fp)
        values=self.source.score(original,self.role)
        for key,logit in values.items():
            if key not in self.head:
                self.head[key]=np.empty((len(self.positions),2117),'f')
            self.head[key][sl]=logit
        self.offset+=len(fp)
        return original,protein

    def project(self,fp,use,batch):
        return self.posterior.offer(fp,use,role=self.role,modes=controls.POST,batch=batch)


@contextmanager
def geometry(size,*,compiled=None):
    native=size>128 if compiled is None else bool(compiled)
    if not native:
        yield controls.links.search.numpy_search,controls.links.numpy_gram
        return
    with TemporaryDirectory(prefix='joint_')as place:
        search,_=controls.links.search.native_search(Path(place))
        gram,_=controls.links.compile_gram(Path(place))
        yield search,gram


def apply(forecasts,*,compiled=None):
    """Only accepted positions receive a prediction. No forecast is invented for an alert."""
    f=forecasts
    if not len(f.positions):
        return Box(orders={},positions=f.positions,use=f.use)
    with threadpool_limits(1,user_api='blas'),geometry(len(f.positions),compiled=compiled)as (search,gram):
        values=controls.predict(f.head,f.names,f.posterior,f.fp,f.raw,f.neutral,f.axis,find=search,gram=gram)
    for result in values.orders.values():
        if result.shape!=(len(f.positions),10) or not (np.diff(np.sort(result,axis=1),axis=1)>0).all():
            raise ValueError('Invalid Joint ranking')
    return Box(orders=values.orders,positions=f.positions,use=f.use,diagnostic=values.evidence)


def predict(session,smiles,clear,*,role='mean',compiled=None):
    """From new SMILES and a required identity mask to all authorised rankings."""
    return apply(session.from_strings(smiles,clear,role=role),compiled=compiled)
