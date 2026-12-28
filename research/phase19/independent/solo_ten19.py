"""Research-only scoring of one molecule's 10 final positions.

Supply the authentic upstream policy state. No development compound indices,
saved prediction lookups, assay outcomes or cross-compound votes are used.
Use a single held_fold for grouped replay and omit it for a truly new molecule.
The four-fit mean for new molecules is a delivery convention and has no
independent evaluation here.
"""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from scipy.special import expit
import json,hashlib
import numpy as np
import torch
from tournament_decide19 import positions,decide
from profiles_model19 import Programme,scores
T=2637
def require(test,text):
    if not test:raise ValueError(text)
def pin(path,digest):
    with path.open('rb')as f:got=hashlib.file_digest(f,'sha256').hexdigest()
    require(got==digest,'Unrecognized item '+path.name)
    return path
def item(base,path,digest):
    full=(base/path).resolve()
    require(base in full.parents,'Outside data root')
    return pin(full,digest)
def graph_api(source,digest):
    path=pin(Path(source),digest)
    spec=spec_from_file_location('registered_solo_co_measurement_graph',path)
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
class SoloTen:
    """The physical root contains 'joint/' and 'independent/'."""
    def __init__(self,root,manifest_sha,cohort,device='cpu',graph_source=None):
        import lightgbm as lgb
        base=Path(root).resolve()
        p=item(base,'independent/solo/manifest.json',manifest_sha)
        card=json.loads(p.read_text())
        require(cohort in ('early','late'),'Unknown historical clock')
        here=Path(__file__).resolve().parent
        for name in ('solo_ten19.py','profiles_model19.py','tournament19.py','tournament_decide19.py'):
            pin(here/name,card['code'][name])
        meta=card['clocks'][cohort]
        weights={name:item(base,name,value)for name,value in meta['files'].items()}
        model=torch.load(weights[meta['net']],map_location='cpu',weights_only=True)
        require(model['id']==meta['id'],'Inconsistent encoder')
        self.net=Programme(model['model']['centre'],'molecule')
        self.net.load_state_dict(model['model'],strict=True)
        self.net.eval().to(device);self.device=device
        self.cohort=cohort
        axis=np.asarray(card['eligible'])
        require(len(axis)==2117 and np.all(np.diff(axis)>0)and 0<=axis[0]<=axis[-1]<T,'Invalid protein list')
        self.codes=np.full(T+1,-1,'i4');self.codes[axis]=np.arange(len(axis))
        self.heads=[]
        for member in meta['heads']:
            gate=lgb.Booster(model_file=str(weights[member['tree']]))
            with np.load(weights[member['coef']],allow_pickle=False)as z:coef=z['weak']
            require(coef.shape==(14,)and np.isfinite(coef).all(),'Invalid orientation')
            self.heads.append((gate,coef))
        require(len(self.heads)==4,'Incomplete calibration')
        if cohort=='late':
            if graph_source is None:graph_source=here.parent/'joint/signed_service19.py'
            g=card['signed_graph'];svc=graph_api(graph_source,g['code'])
            app=svc.SignedGraph(item(base,g['path'],g['sha']),g['sha'])
            require(np.array_equal(axis,np.flatnonzero(app.ok)),'Inconsistent graph receptors')
            self.app=app;self.transform=svc.signed
    def check(self,native,clear):
        require(native.ndim==2 and native.dtype.kind in 'iu'and native.shape[1]>0,'Integer candidate matrix required')
        require(len(native)>0 and clear.shape==(len(native),)and clear.dtype.kind=='b','Boolean clearance required')
        require(((native>=-1)&(native<T)).all(),'Protein address')
        ordered=np.sort(native,axis=1)
        require(not ((ordered[:,1:]==ordered[:,:-1])&(ordered[:,1:]>=0)).any(),'Duplicate native ID')
        require((self.codes[native[native>=0]]>=0).all(),'Unsupported catalogue')
    @torch.inference_mode()
    def molecular(self,packed,receptors):
        """Return seven chemistry logits in trained half precision."""
        n=len(packed)
        require(packed.dtype==np.uint8 and packed.shape==(n,5,256),'Five packed molecular views required')
        self.check(receptors,np.ones(n,bool))
        require(len(receptors)==n,'Molecule alignment')
        result=np.zeros((*receptors.shape,7),'f2')
        for i in range(0,n,256):
            z=slice(i,i+256)
            bits=torch.as_tensor(np.ascontiguousarray(packed[z]),device=self.device)
            loc=torch.as_tensor(self.codes[receptors[z]].clip(0),device=self.device,dtype=torch.long)
            all_logits=scores(self.net(bits))
            dense=all_logits[torch.arange(len(loc),device=self.device)[:,None],loc]
            result[z]=dense.half().cpu().numpy()
        result[receptors<0]=0.
        require(np.isfinite(result).all(),'Non-finite chemistry')
        return result
    def co_report(self,order,native,active_logits,weak_logits,clear):
        """Admission increment. Feed it the original ten, before any revisions."""
        require(self.cohort=='late','The early cohort does not use the supplemental graph')
        self.check(native,clear)
        vote=self.app.votes(order,native,expit(active_logits),expit(weak_logits))
        term=self.app.project(vote,native)
        term[:,:,1]=0.
        return np.where(clear[:,None],2.6*self.transform(term),0.)
    def rank(self,packed,native,utility,prior,clear,held_fold=None):
        """utility is the native ordering scalar before dose and expert review.

        prior is the ten after all upstream review and memory. Receptors not
        present in the native slate retain their position and may not be crossed.
        """
        self.check(native,clear)
        present,slot,margin=positions(native,utility,prior,clear)
        visible=np.where(present,prior,-1)
        raw=self.molecular(packed,visible)
        fold=None
        if held_fold is not None:
            require(isinstance(held_fold,(np.integer,int))and 0<=held_fold<=3,'A scalar calibration fold required')
            fold=np.full(len(packed),int(held_fold),'i4')
        result,proof=decide(prior,present,margin,raw,self.heads,fold)
        proof['chemistry']=raw
        return result,proof
