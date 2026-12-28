"""Native-only experimental ranking changes for a single unlabelled query.

Inputs come from the frozen original path. Propose receives those activations
before any changes. The upstream owner then reruns the incumbent dose, review
and memory steps using the adjusted logits. Finish compares all supported
pairs in the resulting ten. There is no iteration, benchmark lookup, label
access, peer evidence, or dependence on the size of a library.
"""
from pathlib import Path
import json
import numpy as np
from solo_ten19 import SoloTen,pin,item,require
from tournament_decide19 import components
def voter_permutation(native,features,names):
    # Preserve the registered float32 ballot before half precision storage.
    def c(name):return features[names.index(name)].astype('f')
    old=.46*c('order')+.28*c('anchor')+.15*c('prior')+.11*c('leader')
    chemical=.48*c('mol_log')+.29*c('adjust_log')+.23*c('attention_log')
    ballot=.76*old+.24*chemical
    return np.argsort(-np.where(native>=0,ballot,-1.e20),1,kind='stable')
def arrays(native,features,names,activation,columns,votes):
    # Local shape is [channels, molecules, 72 original candidates].
    m=len(native)
    require(native.shape==(m,72)and features.shape==(len(names),m,72),'Unexpected native tensor')
    require(features.dtype==np.float32 and activation.shape==(m,72,7),'Input precision or position')
    require(np.isfinite(features).all()and np.isfinite(activation).all(),'Non-finite supplied activations')
    require(len(names)==len(set(names))and set(columns+votes)<=set(names),'Missing or duplicate input feature')
    require(((native>=0).sum(1)>=10).all(),'Insufficient native offers')
    i=np.arange(m)[:,None]
    seq=voter_permutation(native,features,names)
    available=native[i,seq]>=0
    def c(name):return features[names.index(name)][i,seq].astype('f2').astype('f')
    base=[np.arcsinh(c(name))for name in columns]
    poll=np.zeros_like(native,dtype='f')
    for v in votes:
        z=c(v);key=np.where(available,z,-1.e6)
        order=np.argsort(-key,1,kind='stable')
        ix=np.argsort(order,1)
        top=key[i,order[:,:2]]
        diff=z-np.where(ix>0,top[:,:1],top[:,1:])
        base.extend((z,np.arcsinh(diff),np.log1p(ix.astype('f')),ix==0))
        poll+=(1./(1.5+ix)).astype('f')
    reliability=1.-(np.where(available,poll,-1.).max(1,keepdims=True)/(len(votes)/1.5)).clip(0.,1.)
    j=np.broadcast_to(np.arange(72),(m,72))
    base.extend((poll,np.ones_like(poll),j==0,np.log1p(j),np.zeros_like(poll)))
    known=np.stack(base,axis=2).astype('f')
    h=components(activation[i,seq].astype('f2'))
    interaction=np.stack([h[:,:,k]*reliability for k in (0,1,2,3,9)],axis=-1)
    raw=np.concatenate((h,interaction),axis=-1)
    require(known.shape==(m,72,102)and raw.shape==(m,72,19),'Feature dimensions')
    require(np.isfinite(raw).all()and np.isfinite(known).all(),'Non-finite feature')
    return known,raw,seq
def centre(native,entry,draw):
    m=len(native)
    select=np.argsort(-np.where(native>=0,entry,-np.inf),1,kind='stable')[:,:10]
    level=np.take_along_axis(draw,select,1).mean(1,keepdims=True)
    return np.where(native>=0,draw-level,0.)
class Compact:
    def __init__(self,root,manifest_sha,device='cpu',graph_source=None):
        base=Path(root).resolve()
        card=json.loads(item(base,'independent/compact/service.json',manifest_sha).read_text())
        pin(Path(__file__),card['code'])
        self.model=SoloTen(base,card['ten'],'late',device,graph_source)
        self.columns=card['base']
        self.votes=card['votes']
        self.fits=[]
        for member in card['files']:
            with np.load(item(base,member['file'],member['sha']),allow_pickle=False)as f:
                beta=f['molecule_raw'].astype('f')
                gamma=f['molecule_known'].astype('f')
            require(beta.shape==(19,)and gamma.shape==(102,),'Invalid linear contrast')
            self.fits.append((beta,gamma))
        require(len(self.fits)==4,'Incomplete correction')
    def correction(self,native,features,names,activation,entry,held_fold=None):
        names=list(names)
        require(entry.shape==native.shape and np.isfinite(entry[native>=0]).all(),'Admission scalar')
        if held_fold is not None:
            require(isinstance(held_fold,(int,np.integer))and 0<=held_fold<=3,'Invalid calibration fold')
        x,z,seq=arrays(native,features,names,activation,self.columns,self.votes)
        # Compensate chemistry for the portion that the native voter
        # differences explain under the fitted local information metric.
        values=[]
        for b,g in (self.fits if held_fold is None else [self.fits[held_fold]]):
            d=(z.reshape(-1,19)@b-x.reshape(-1,102)@g).reshape(native.shape)
            restored=np.take_along_axis(d,np.argsort(seq,1),1)
            values.append(centre(native,entry,restored))
        return np.mean(values,axis=0)
    def propose(self,packed,native,features,names,initial,active_logits,weak_logits,entry,utility,
                distances,clear,*,held_fold=None,protected=True):
        """Apply the historical graph once, and at most one chemistry update.

        distances are historical B, C, P23 and W similarities. clear is a hard
        veto for aliases or unsupported inputs. All logits refer to the original
        native ID order. features is float32 with feature index first.
        """
        self.model.check(native,clear)
        require(distances.shape==(len(native),4)and np.isfinite(distances).all()and
                ((distances>=0)&(distances<=1)).all(),'Four historical similarities required')
        require(entry.shape==native.shape==utility.shape and np.isfinite(utility[native>=0]).all(),'Original scalar order')
        graph=self.model.co_report(initial,native,active_logits,weak_logits,clear)
        take=clear&(distances.max(1)<.5)if protected else clear
        chemistry=self.model.molecular(packed,native)
        diff=self.correction(native,features,names,chemistry,entry,held_fold)
        draw=np.where(take[:,None],diff,0.)
        return entry+graph+draw,utility+draw,dict(enabled=take,graph=graph,delta=draw,unrestricted=diff)
    def finish(self,packed,native,updated_utility,reviewed,clear,*,held_fold=None):
        """Supply the actual ten after dose, review and memory."""
        return self.model.rank(packed,native,updated_utility,reviewed,clear,held_fold)
