"""Raw molecule to pre-panel model inputs, with independent fold provenance.

The frozen path keeps the public Phase XVII encoder and its all-fold Phase XV
ensemble. The held path is only for replay of explicitly excluded development
roles. Neither path uses roster identities or saved evaluation features.
"""
from pathlib import Path
from types import SimpleNamespace
from copy import copy
import sys,json,time,os
import numpy as np
from contract20 import (Config,codec,need,legacy_module,BLOCKS,PROTOCOL,FILE,ORDER,
                        check,sha,inputs,combine,durable)
def setup(config):
    need(__debug__,'Enable Python assertions')
    need(np.__version__=='2.4.6','Use NumPy 2.4.6 for the CUDA leg')
    config.install()
    proof=config.verify()
    from aigis.phase15.predictor import bind
    import aigis.phase17.stacked as stack
    need(Path(stack.__file__).resolve()==config.path('source')/'aigis/phase17/stacked.py',
         'Unexpected package version')
    check(stack.__file__,ORDER,lf=True)
    bind(config.assets,config.native,config.nomination_python)
    return proof

def deterministic(config):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    need(not torch.cuda.is_initialized(),'Use a dedicated, fresh CUDA process')
    need(os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'and os.getenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','0')=='0',
         'Unexpected cuBLAS policy')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True,warn_only=False)
    need(torch.cuda.is_available(),'The original front end requires CUDA')
    device=torch.device(config.device)
    need(device.type=='cuda'and device.index is not None,'Provide an explicit CUDA device')
    return torch,device

def excluded(proposal,rank,role):
    """Create a view over the designated held boosters without editing model files."""
    from aigis.phase15._stack.cascade import apply_trees
    need(type(role)is int and 0<=role<4,'Bad omission role')
    def one(a):
        need(len(a)==4,'Expected four separately fitted models')
        return [a[role]]
    def banks(source):
        return {name:one(model)for name,model in source.items()}
    front=copy(proposal)
    front.origin_models=one(proposal.origin_models)
    front.prior=proposal.prior[[role]]
    front.gbt=banks(proposal.gbt)
    front.upper=banks(proposal.upper)
    front.nns=banks(proposal.nns)
    back=copy(rank)
    for label in ('messages','mixer'):
        orig=getattr(rank,label)
        child=copy(orig);child.mods=banks(orig.mods)
        setattr(back,label,child)
    def forest(path):
        rank.forest(path)
        models=one(rank.boosters[path])
        return lambda matrix,names:apply_trees(models,matrix,names,rank.threads)
    back.forest=forest
    return front,back

def package(smiles,x,values,primary):
    from aigis.phase15.witness.history import Candidates
    from aigis.phase15._stack.development import response_inputs
    from aigis.phase15._stack.nominations import top14
    from aigis.phase15.molecular.dose import order
    slate=Candidates.build(response_inputs(values,primary,x.packed),cohort='23')
    return codec.Outbound(smiles).predict(slate,x.graph,x.text,supply=top14,dose_solver=order,source=values[6])

class _Request:
    """Share only the query-local graph aggregate for identical nominated IDs."""
    def __init__(self,mol):
        self.mol=mol
        self.memo=None
    def __getattr__(self,key):
        return getattr(self.mol,key)
    def evidence(self,q,t):
        if self.memo is None:
            self.memo=(q.copy(),t.copy(),self.mol.evidence(q,t))
        else:
            np.testing.assert_array_equal(self.memo[0],q)
            np.testing.assert_array_equal(self.memo[1],t)
        return self.memo[2]

class Encoder:
    """One worker holds a single immutable molecular bundle.

    predict is the shape-stable public interface. batch is a diagnostic call
    which preserves the upstream variable batch dimension and may differ.
    """
    def __init__(self,config,*,event=None):
        self.config=config if isinstance(config,Config)else Config(**config)
        cfg=self.config
        self.event=event or (lambda *a:None)
        self.proof=setup(cfg)
        self.torch,self.device=deterministic(cfg)
        if os.name=='nt':
            self.torch.cuda.set_per_process_memory_fraction(.75,self.device)
        from aigis.phase15 import catalogue,molecular
        from aigis.phase15._stack import branches,cascade
        from aigis.phase15.molecular.encoders import matmul
        from aigis.phase15.molecular.precompute import open_cache
        from aigis.phase17.stacked import Predictor
        self.matmul=matmul;self.predictor=Predictor
        root=cfg.path('assets')
        entry=SimpleNamespace(root=root,axis=catalogue(root),_refinement=None,device=self.device)
        with self.torch.cuda.device(self.device),matmul('high'):
            entry.encoder=molecular.MolecularEngine(root,device=self.device,w_cache=cfg.path('graph_cache'))
            self.event('encoder')
            entry.branches=branches.Branches(cfg.threads)
            self.event('branches')
            entry.proposal=cascade.CandidateStack(cfg.threads)
            entry.base=cascade.RankStack(cfg.threads,device=self.device,development=True)
            self.event('models')
        rows=legacy_module('raw_rows19',BLOCKS)
        bank=open_cache(entry.encoder.assets,cfg.path('graph_cache'))
        self.reader=rows.Blocks(bank)
        bank._mmap.close()
        entry.encoder._w_graph=self.reader
        self.default=entry
        self.event('ready')
    def _entry(self,role):
        entry=copy(self.default)
        if role is not None:
            entry.proposal,entry.base=excluded(entry.proposal,entry.base,role)
        return entry
    def batch(self,smiles):
        """Direct unmodified prediction call, preserving the supplied shape."""
        words=inputs(smiles)
        entry=self._entry(self.config.fold)
        entry.model=codec.Outbound(words)
        packet=self.predictor._score(entry,words)
        need(len(words)==len(packet['fp']),'Changed query count')
        return packet
    def predict(self,smiles):
        """Canonical independent entry. The numerical input shape is always one."""
        words=inputs(smiles)
        return combine([self.batch(s)for s in words])
    def compare_roles(self,smiles,roles,*,branches=None,record=None):
        """Controlled replay with one raw encoding per query and the same candidate pool."""
        words=inputs(smiles)
        need(roles and len(set(roles))==len(roles),'Supply distinct roles')
        entry=self.default
        with self.torch.cuda.device(self.device),self.torch.inference_mode(),self.matmul('high'):
            x=entry.encoder.encode(words)
            five=x.packed
            self.event('embedded')
            m,hits=(entry.branches if branches is None else branches)(five)
            self.event('retrieved')
            mol=_Request(entry.encoder.predict(x,m['wide_rank'],m['aigis_expand']))
            coords=entry.proposal.propose(five,m,mol)
            q,t,h,*_,bio=coords
            self.event('proposed')
            out={}
            for role in roles:
                e=self._entry(role)
                data,evidence=e.proposal.first(five,m,hits,mol,coords)
                self.event('first',role)
                packet,primary=e.base.rank(m,q,t,h,data,evidence,bio,mol,development=True)
                out[role]=package(words,x,packet,primary)
                if record is not None:record(role,packet,primary)
                self.event('ranked',role)
            return out
    def issue(self,smiles,folder,*,diagnostic=False):
        """Emit a validated request. Never reuse a previous request directory."""
        home=Path(folder)
        home.mkdir(parents=True,exist_ok=False)
        start=time.monotonic()
        payload=(self.batch if diagnostic else self.predict)(smiles)
        return issue(home,payload,self.config,self.proof,kind='variable'if diagnostic else 'single',
                     seconds=round(time.monotonic()-start,4))

def issue(folder,packet,config,proof,*,kind,seconds):
    spec=codec.save(folder/'input.npz',packet)
    info=dict(protocol=PROTOCOL,manifest=FILE,encoder=sha(__file__),mode=config.mode,fold=config.fold,
              count=len(packet['fp']),shape=kind,verified=proof,seconds=seconds,packet=spec)
    durable(folder/'request.json',info)
    return info

