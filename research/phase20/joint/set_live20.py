"""One-library set predictor. Neither training records nor receiver IDs are consulted."""
from types import SimpleNamespace as Box
from pathlib import Path
import json
import numpy as np
import torch

import ballot_live20 as voter
import ballot_rank20 as rank
import set_attention20 as net
import set_fields20 as graph

SEEDS=('fullA','fullB','fullC')
OTHERS=('pooled','competition','peers','exposure','sign','unranked','wide')
CHECKS=tuple(f'{role}_12' for role in SEEDS+OTHERS)+tuple(f'{role}_6' for role in SEEDS)
STYLES=('set','fixed','first','one','free','active','report','signed','cautious','price','protect',
        'confirm','rank','midpoint','fused','strict','evidence')+SEEDS+OTHERS
ROWS=192


def versions():
    sources=(voter,voter.chemistry,rank,net,graph,graph.votes)
    return {Path(y.__file__).name:Path(y.__file__) for y in sources}


def requirement(mode):
    if mode in OTHERS+SEEDS:
        return (mode+'_12',)
    if mode=='midpoint':
        return tuple(seed+'_6' for seed in SEEDS)
    if mode not in STYLES:
        raise ValueError('Unknown set policy')
    return tuple(seed+'_12' for seed in SEEDS)


def pool(s):
    """Equal-weight mean of the three per-seed log probabilities."""
    x=-np.logaddexp(0.,-s.astype('f8'))
    p=x.mean(axis=0)
    return .6*p[:,:,0]+.4*(p[:,:,1]+p[:,:,2]),p


def rerank(batch,logits,modes,*,eligible=None,locked=None):
    start=batch.ids[:,:10]
    columns={key:j for j,key in enumerate(batch.names)}
    def feature(key):
        return batch.x[:,:,columns[key]].astype('f8')
    no_peer=feature('contact_count')[:,0]==0
    out={}
    computed={}
    for mode in modes:
        names=requirement(mode)
        if names not in computed:
            computed[names]=pool(np.stack([logits[k] for k in names],axis=0))
        score,p=computed[names]
        if mode=='active':
            score=p[:,:,0]
        elif mode in ('report','exposure'):
            score=p[:,:,1]
        elif mode=='signed':
            score=p[:,:,1]+p[:,:,2]
        elif mode=='cautious':
            score=score+.5*p[:,:,2]-.25*rank.PRIOR
        elif mode=='price':
            score=score-.35*rank.PRIOR
        elif mode=='rank':
            score=feature('strength')+4.*feature('common_value')
        elif mode=='fused':
            joint=feature('strength')+4.*feature('common_value')
            score=score+.40*np.log(joint+.02)
        elif mode=='strict':
            score=score+.65*p[:,:,2]
        positions=batch.ids
        if mode in ('confirm','evidence'):
            allow=(feature('count')>=2)|(feature('strength')>0.)
            if mode=='evidence':
                allow|=(feature('leader_count')>0)&(feature('best_blend')>.55)
            positions=np.where(allow,positions,-1)
            np.testing.assert_array_equal(positions[:,:10],start)
        value=rank.choose(positions,score,limit={'fixed':0,'one':1,'free':10}.get(mode,2),
                          first=mode=='first',eligible=eligible,locked=locked)
        stay=no_peer
        if mode=='protect':
            stay=stay|(feature('best_blend')[:,0]<.35)
        value[stay]=start[stay]
        out[mode]=value
    return out


class Predictor:
    """Read a portable signed directory. Modes may be limited at construction."""
    def __init__(self,folder,signature,*,modes=('set',)):
        folder=Path(folder)
        doc=json.loads(voter.verify(folder/'index.json',signature).read_text())
        if doc['max_year']!=2022 or sorted(doc['trained'])!=sorted(CHECKS):
            raise ValueError('Wrong schedule or training clock')
        for name,path in versions().items():
            voter.verify(path,doc['sources'][name])
        voter.verify(Path(__file__),doc['inference'])
        if doc['speakers']!=list(graph.SPEAKER) or len(doc['fields'])!=68:
            raise ValueError('Wrong field count or speaker definition')
        self.columns=doc['fields']
        self.models={}
        self.checks=doc['records']
        for key in dict.fromkeys(h for mode in modes for h in requirement(mode)):
            spec=doc['trained'][key]
            file=voter.verify(folder/(key+'.pt'),spec['model'])
            model=net.Net(**spec['parameters'])
            model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            self.models[key]=model.eval()
        if not self.models:
            raise ValueError('No model selected')

    @torch.inference_mode()
    def logits(self,batch,which):
        """Pad to a fixed physical block size so the last row has the same arithmetic."""
        rows=len(batch.mask)
        if not 1<=rows<=ROWS:
            raise ValueError('Unexpected set tensor')
        def values(array):
            value=array
            if rows!=ROWS:
                value=np.empty((ROWS,*array.shape[1:]),dtype=array.dtype)
                value[:rows]=array
                value[rows:]=array[-1]
            return torch.from_numpy(value)
        inputs=(values(batch.v).float(),values(batch.geometry).float(),values(batch.ballot),values(batch.mask))
        out={}
        for key in which:
            if key not in self.models:
                raise ValueError('Requested mode was not included at construction')
            y=self.models[key](*inputs)[:rows].numpy()
            if y.shape!=(rows,26,3) or not np.isfinite(y).all():
                raise ValueError('Numerical prediction')
            out[key]=y
        return out

    def given(self,order,g,*,modes=('set',),eligible=None,locked=None,step=ROWS):
        """A geometry supplied here must already satisfy all alias and role checks."""
        if not modes or len(set(modes))!=len(modes) or not 1<=step<=ROWS:
            raise ValueError('Expected distinct policies and a valid batch size')
        which=tuple(dict.fromkeys(h for mode in modes for h in requirement(mode)))
        results={key:np.full_like(order,-1,dtype='i2') for key in modes}
        covered=np.zeros(len(order),bool)
        for rows,batch,tensors in graph.sample(order,g,step=step):
            if list(batch.names)!=self.columns:
                raise ValueError('Unexpected candidate schema')
            scores=self.logits(tensors,which)
            part=rerank(batch,scores,modes,eligible=eligible,locked=None if locked is None else locked[rows])
            for key,value in part.items():
                results[key][rows]=value
            if covered[rows].any():
                raise AssertionError('Duplicate receiving rows')
            covered[rows]=True
        if not covered.all():
            raise AssertionError('Missing receiving rows')
        for value in results.values():
            graph.votes.rank_input(value)
        return results

    def predict(self,order,fp,raw,neutral,clear,*,modes=('set',),eligible=None,locked=None,
                search=voter.chemistry.numpy_search,step=ROWS):
        """Ten upstream ranks and five packed fingerprints for one supplied library.

        Raw and neutral are connectivity keys. Each false entry of clear disallows
        all its molecular aliases as recipients and senders. A false target role
        in eligible or a true rank position in locked holds that position fixed.
        """
        x=graph.votes.rank_input(order)
        if len(x)==0:
            raise ValueError('Empty library')
        g=voter.voters(raw,neutral,fp,clear,x,search=search)
        answers=self.given(x,g,modes=modes,eligible=eligible,locked=locked,step=step)
        n=(g.edge>=0).sum(1)
        keep=(~g.clear)|(n==0)
        for value in answers.values():
            np.testing.assert_array_equal(value[keep],x[keep])
        return Box(orders=answers,clear=g.clear,voters=n,owner=g.omit)
