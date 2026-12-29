"""Portable, label-free Joint re-ranking of supplied ten-item forecasts.

Only the in-memory chemistry, signed models and the actual supplied list are
consulted. The caller must provide the molecular veto and any protected roles.
"""
from types import SimpleNamespace as Box
from pathlib import Path
import hashlib
import json
import numpy as np
import ballot_fields20 as fields
import ballot_rank20 as rank
import context_kernel20 as chemistry


def verify(path,sha):
    if len(sha)!=64 or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Changed '+path.name)
    return path


def voters(raw,neutral,fp,active,order,*,search=chemistry.numpy_search):
    """One representative per alias owner; no barred donor or self-vote."""
    from library_graph19 import components
    m=len(order)
    if fp.shape!=(m,5,256) or fp.dtype!=np.uint8 or active.shape!=(m,) or active.dtype!=bool:
        raise ValueError('Five packed prints and a molecular eligibility mask are required')
    if any(v.shape!=(m,) or v.dtype.kind not in 'SU' or not np.all(np.char.str_len(v)>0) for v in (raw,neutral)):
        raise ValueError('Connectivity keys are required')
    owner=components(raw,neutral,fp)
    ok=np.bincount(owner,weights=~active)[owner]==0
    key=np.asarray([hashlib.sha256(v).hexdigest() for v in fp],'S64')
    tie=np.asarray([hashlib.sha256(v).hexdigest() for v in order],'S64')
    permutation=np.lexsort((tie,neutral,raw,key))
    permutation=permutation[ok[permutation]]
    _,at=np.unique(owner[permutation],return_index=True)
    rep=permutation[np.sort(at)]
    graph=chemistry.assemble(fp,rep,owner,ok,search=search)
    graph.sim=graph.sim.astype('f2')
    graph.unit=np.zeros(m,'i4')
    graph.reference=rep
    graph.omit=owner
    graph.clear=ok
    return graph


class Predictor:
    """Frozen heads with explicit chemistry-only reference selection."""
    def __init__(self,directory,index_sha,*,threads=1):
        import lightgbm as lgb
        if threads<1:
            raise ValueError('Threads')
        folder=Path(directory)
        data=json.loads(verify(folder/'index.json',index_sha).read_text())
        if data['periods']!=[1,2] or data['cutoff']!=2022:
            raise ValueError('Expected pre-2023 model')
        if set(data['heads'])!={'active','observed','response','order'}:
            raise ValueError('Missing or additional head')
        verify(Path(fields.__file__),data['features'])
        verify(Path(chemistry.__file__),data['kernel'])
        verify(Path(rank.__file__),data['decisions'])
        self.names=data['columns']
        self.threads=threads
        self.models={}
        for name,tok in data['heads'].items():
            p=verify(folder/(name+'.txt'),tok)
            model=lgb.Booster(model_file=str(p))
            if model.feature_name()!=self.names:
                raise ValueError('Differing model schema')
            self.models[name]=model

    def logits(self,offers):
        if offers.names!=self.names or offers.x.shape!=(*offers.ids.shape,len(self.names)):
            raise ValueError('Unexpected opportunity layout')
        valid=offers.ids>=0
        v=offers.x[valid].astype('f')
        raw={}
        for name,model in self.models.items():
            s=model.predict(v,num_threads=self.threads,raw_score=True).astype('f')
            if not np.isfinite(s).all():
                raise ValueError('Non-finite model')
            raw[name]=np.zeros(offers.ids.shape,'f')
            raw[name][valid]=s
        return raw

    def given(self,order,graph,*,modes=(rank.PRIMARY,),eligible=None,locked=None,step=512):
        """Use a prevalidated geometry. Intended for replay and controls."""
        predictions={a:np.full_like(order,-1,'i2') for a in modes}
        for j,z in fields.extract(order,graph,step=step):
            raw=self.logits(z)
            freeze=None if locked is None else locked[j]
            for mode,decision in rank.decisions(z,raw,modes,locked=freeze,eligible=eligible).items():
                predictions[mode][j]=decision
        for v in predictions.values():
            fields.rank_input(v)
        return predictions

    def predict(self,order,fp,raw,neutral,clear,*,modes=(rank.PRIMARY,),eligible=None,locked=None,
                search=chemistry.numpy_search,step=512):
        """Accept ranked target IDs and packed fingerprints for a single library.

        Raw and neutral are molecule connectivity keys. False in clear excludes
        both directions for every alias. False in eligible fixes a target role
        wherever it occurs. True in locked fixes a cell of the original order.
        """
        order=fields.rank_input(order)
        graph=voters(raw,neutral,fp,clear,order,search=search)
        answers=self.given(order,graph,modes=modes,eligible=eligible,locked=locked,step=step)
        for decision in answers.values():
            np.testing.assert_array_equal(decision[~graph.clear],order[~graph.clear])
        return Box(orders=answers,clear=graph.clear,voters=(graph.edge>=0).sum(1),owner=graph.omit)
