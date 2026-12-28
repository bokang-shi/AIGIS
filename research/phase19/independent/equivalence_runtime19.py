"""Replay established anonymous graph scores plus paired learned graph responses.

This module uses only historical encoders, fitted coefficient vectors and the
existing topology service. Each molecular encoding is evaluated as a singleton.
The assignment control stays available, with its own calibration weights.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,log_expit
import torch
import skeleton_runtime19 as graph
from skeleton_runtime19 import check,verified,S,k

ARMS=('paired','permuted')
TRAINED='2f0de506cc31b1b3f77aaa809f1480f6a1a74113f4070f4ee9d0d077278b981e'
STUDY='808db4b3a1c7b893702e9c0dac2b74ec2fd5d341b589cc28a2b4a9a493bca469'
PT={'paired':('5061f222230559e95d8d6377c57b68a0e00df57facaaf505965e4a98292bff33',
              '54a2bad6a44254b47f65bbd892b6e2142936cc57ad4695d0c07ca26d217cfa77'),
    'permuted':('a355306b52c9966bc2279dc7197004ec948052ad417c62760d871d2ac6f5eb08',
                'dfeacc3107ec55fc0262b8ec76226755292711cef04539fd19c077b4fb80baf1')}
LAYOUT={'equivalence_model19':'0622d963c310a61a6a32beb960e8747bc8d01509ca5d21e3a64c876f0d97368c',
        'profiles_model19':'e792fe7153d36e8c9c48232c3a2ea429d61571fa90a8683b122af7ccf71e102d'}

def restore(path,arm):
    import equivalence_model19 as model
    import profiles_model19 as encoder
    for obj in (model,encoder):verified(obj.__file__,LAYOUT[obj.__name__])
    digest,protocol=PT[arm]
    data=torch.load(verified(path,digest),map_location='cpu',weights_only=True)
    check(data['id']==protocol and len(data['history'])==18,'Incomplete neural model')
    with torch.random.fork_rng(devices=[]):
        net=model.Model([torch.zeros_like(data['model'][n+'.mu'])for n in ('b','a')],arm)
        net.load_state_dict(data['model'],strict=True)
    net.requires_grad_(False);net.eval()
    return net

def calibration(paths,receipts):
    root=Path(paths);cards=Path(receipts)
    receipt=json.loads(verified(cards/'signed.json',TRAINED).read_text())
    check(receipt['same']==STUDY and not receipt['held_outcomes'],'Unverified study scope')
    out={}
    for role in range(4):
        info=json.loads(verified(cards/f'fold{role}.json',receipt['proof'][str(role)]).read_text())
        check(info['setup']==receipt['setup']and info['k']==role and not info['pilot'],'Unverified calibration')
        check(not info['held_outcomes']and not info['group_overlap'],'Invalid role isolation')
        name=f'weights_{role}.npz'
        with np.load(verified(root/name,info['files'][name]),allow_pickle=False)as data:
            for arm in ARMS:
                for field,size in [('raw',35),('known',215)]:
                    tag=f'active__{arm}_{field}'
                    w=data[tag]
                    check(w.shape==(size,)and np.isfinite(w).all(),'Invalid fitted weights')
                    out[f'f{role}__'+tag]=w
    return out

def columns(logits,normalizers):
    # Normalize over all 2,117 receptors of this molecule. No other
    # molecule changes these coefficients or the selected population.
    u,y,v,z=logits.astype('f').T
    a,b,c=normalizers.astype('f').T
    fields=[]
    for score,response in ((u-a,y),(v-b,z),(.5*(u+v)-c,.5*(y+z))):
        positive=score+log_expit(response)
        negative=score+log_expit(-response)
        fields.extend((score,response,positive,negative,np.exp(positive.clip(max=0)),
                       np.exp(negative.clip(max=0)),np.maximum(positive+5.,0.),
                       np.maximum(score+3.,0.),expit(response),response*np.exp(score.clip(max=0))))
    dr=(v-b)-(u-a);ds=z-y
    fields.extend((np.abs(dr),np.abs(ds),np.tanh(ds*.5)*np.tanh(dr*.5),
                   ds*np.tanh(dr*.5),np.minimum(1.,np.abs(ds))*np.maximum(dr,0.)))
    value=np.column_stack(fields).astype('f',copy=False)
    check(value.shape==(len(logits),35)and np.isfinite(value).all(),'Invalid evidence')
    return value


@torch.inference_mode()
def infer(net,vectors,rows,code):
    """Evaluate in canonical CPU order. No query pool or peer normalisation."""
    check(vectors.ndim==4 and vectors.shape[1:]==(2,3,256)and vectors.dtype==np.uint8,'Graph input')
    check(code.shape==rows.shape and np.all((code>=0)&(code<S)),'Unknown receptor')
    x=torch.from_numpy(np.ascontiguousarray(vectors))
    scores=torch.cat([net(item)for item in x.split(1)],dim=0)
    # Compute exposure over all receptors per query using the same singleton
    # dispatch in the singleton, mixed, duplicated and reversed library cases.
    total=torch.stack((scores[...,0],scores[...,2],.5*(scores[...,0]+scores[...,2])),-1)
    normal=torch.cat([torch.logsumexp(v,1)for v in total.split(1)])
    logits=scores.numpy()[rows,code].copy()
    normal=normal.numpy()[rows].copy()
    check(np.isfinite(logits).all()and np.isfinite(normal).all(),'Invalid neural outputs')
    return logits,normal

def project(fields,base,weights,fold):
    class Joined:
        def get(self,name):return fields[name]
    return graph.raw_columns(Joined(),base,weights,ARMS,fold)

class Runtime(graph.GraphOrder):
    def __init__(self,*args,checkpoints,coefficients,receipt,**kw):
        super().__init__(*args,**kw)
        self.net={arm:restore(Path(checkpoints)/(arm+'.pt'),arm)for arm in ARMS}
        self.projection=calibration(coefficients,receipt)
    def values(self,strings,packed,native,known,held_fold=None,arms=graph.ARMS):
        check(known.shape==(*native.shape,140)and np.isfinite(known).all(),'Native basis')
        check(held_fold is None or held_fold in range(4),'Unknown held role')
        check(not set(arms)-set(graph.ARMS),'Unrecognized topology')
        evidence,i,j=self.evidence(strings,np.ascontiguousarray(packed),native)
        basis=np.column_stack((known[i,j],evidence.get('ordinary')))
        previous=graph.raw_columns(evidence,basis,self.weights,arms,held_fold)
        base=np.column_stack((basis,evidence.get('anonymous')))
        check(base.shape==(len(i),215),'Unexpected basis')
        code=self.service.model.codes[native[i,j]]
        vectors=k.parse([(s,fp[0].tobytes())for s,fp in zip(strings,packed)])[1]
        predicted={a:infer(net,vectors,i,code)for a,net in self.net.items()}
        features={a:columns(z.astype('f2'),off)for a,(z,off)in predicted.items()}
        new=project(features,base,self.projection,held_fold)
        result={}
        for name,values in {**previous,**{'neural_'+a:z for a,z in new.items()}}.items():
            z=np.zeros_like(native,'f');z[i,j]=values;result[name]=z
        return result,(i,j,base,predicted)
    def contributions(self,strings,packed,native,known,held_fold=None,arms=graph.ARMS):
        return self.values(strings,packed,native,known,held_fold,arms)[0]

