"""Pure Joint decision layer. No access to training or held responses."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.special import log_expit
from signed_service19 import verify,decide
from library_direct19 import GRAPH,SignedGraph

HEADS=('teacher','outcome','detection','measured','trade')
VARIANTS=('teacher','outcome','detection','trade','measured','paired','backed','vote','safety','direct')
def logits(fields):
    # A retrieval label is an annotation. Only the measured head estimates
    # the sign conditional on a genuine report.
    report,active,chemical=[fields[k]for k in ('detection','outcome','teacher')]
    conditional=fields['measured']
    density=report+log_expit(conditional)
    preference=log_expit(conditional).clip(-2.5,0.)
    evidence=.68*active+.32*density
    combined=.59*chemical+.41*evidence
    anchor=fields['backup']
    first=.42*fields['trade']+.58*combined
    return dict(teacher=(chemical,chemical),outcome=(active,active),trade=(fields['trade'],fields['trade']),
                detection=(density,density),measured=(evidence,evidence),
                paired=(evidence,combined),backed=(.44*combined+.56*fields['admission'],.52*combined+.48*anchor),
                vote=(combined,first),safety=(combined+.36*preference,first+.24*preference),
                direct=(fields['admission'],anchor))
def choose(fields,ok,policies=VARIANTS):
    valid=fields['candidates']
    fixed=fields['primary']
    eligible=fields['eligible']
    out={}
    scores=logits(fields)
    for name in policies:
        order=decide(valid,*scores[name],ok)
        order[~eligible]=fixed[~eligible]
        out[name]=order
    return out
def sha(path):
    with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Forest:
    def __init__(self,folder,signature,threads=2):
        import lightgbm as lgb
        folder=Path(folder)
        verify(sha(folder/'models.json')==signature,'Model signature mismatch')
        spec=json.loads((folder/'models.json').read_text())
        self.names=tuple(spec['features'])
        self.models={}
        for key in HEADS:
            path=folder/(key+'.txt')
            verify(sha(path)==spec['files'][path.name],'Invalid '+key)
            model=lgb.Booster(model_file=str(path))
            verify(tuple(model.feature_name())==self.names,'Field mismatch')
            self.models[key]=model
        self.threads=threads
        self.app=SignedGraph(folder/'signed_graph.npz',GRAPH)
    def forecast(self,frame):
        verify(frame.names==self.names,'Feature signature changed')
        t,c=np.nonzero(frame.candidates>=0)
        v=frame.features[t,c].astype('f')
        result={}
        for key,model in self.models.items():
            score=model.predict(v,num_threads=self.threads,raw_score=True)
            result[key]=np.zeros(frame.candidates.shape,'f')
            result[key][t,c]=score
        result.update(candidates=frame.candidates,primary=frame.independent,eligible=frame.trust>0,
                      admission=frame.admission.astype('f'),backup=frame.backup.astype('f'))
        return result
    def predict(self,graph,primary,native,logits,policies=VARIANTS):
        from library_profile19 import build
        return choose(self.forecast(build(self.app,graph,primary,native,logits)),self.app.ok,policies)
