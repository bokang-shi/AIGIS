"""Historical W reporting, with neutral-graph and reassignment controls.

The older graph runtime produces two neural activations and a 215-column
conditioning matrix. Reuse the latter and the checked native search library.
This class never accepts labels, molecule identifiers or pre-issued placements.
"""
from pathlib import Path
import copy,gzip,json,threading
import numpy as np
import skeleton_runtime19 as graph
import equivalence_runtime19 as paired
from skeleton_runtime19 import check,verified,read,T,S,k,CHUNK

ACTIVE=('typed','typed_null','anonymous')
FORECAST='ccdb1f544490afca974a6a561accb0f1c139d47854308d8533477091bb875e3d'
N=326711
SLOTS={'typed':('registered','typed'),'typed_null':('displaced','typed'),
       'anonymous':('registered','anonymous')}

class Historical(graph.GraphOrder):
    """Reference tables only. Ordinary retrieval comes from the old graph branch."""
    def __init__(self,service,model_path,manifest,expected):
        card=json.loads(verified(manifest,expected).read_text())
        check(card['trained']==FORECAST and not card['compounds_in_query_bank']and not card['held_outcomes'],
              'Invalid historical fit')
        check(tuple(card['arms'])==ACTIVE and card['history']==N and card['rdkit']==k.rdBase.rdkitVersion,
              'History version mismatch')
        graph.verified(k.__file__,graph.KERNEL)
        self.service=service.service;self.functions=service.functions;self.threads=service.threads
        for name,h in card['compiler_source'].items():verified(graph.CODE/name,h)
        self.lock=threading.Lock()
        root=Path(model_path)
        def file(name):return verified(root/name,card['files'][name])
        self.n=N
        self.graph=read(file('forests.npz'))
        self.weights=read(file('calibration.npz'))
        registry=json.loads(gzip.decompress(file('registry.json.gz').read_bytes()))
        self.shapes={v:i for i,v in enumerate(registry['shapes'])}
        self.vocabulary={v:i for i,v in enumerate(registry['rings'])}
        del registry
        support=read(file('support.npz'))
        support['channels']=np.load(file('topology.npy'),mmap_mode='r',allow_pickle=False)
        self.buffers={}
        for name,v in support.items():
            check(len(v)==self.n,'Unexpected historical support')
            buf=np.empty((CHUNK+self.n,*v.shape[1:]),v.dtype)
            buf[CHUNK:]=v
            self.buffers[name]=buf
        roles=read(file('roles.npz'))
        np.testing.assert_array_equal(roles['eligible'],service.data['eligible'])
        banks={}
        for tag in ('registered','displaced'):
            bank=dict(bank=np.arange(N,dtype='i4'))
            for key in ('who','alias','ptr'):bank[key]=roles[tag+'_'+key]
            check(bank['ptr'].shape==(2*S+1,)and np.all(np.diff(bank['ptr'])>=0),'Role archive')
            check(bank['ptr'][-1]==len(bank['who'])==len(bank['alias'])==861945,'Source count')
            check(bank['who'].min()==0 and bank['who'].max()==N-1,'Out-of-bounds address')
            banks[tag]=bank
        np.testing.assert_array_equal(banks['registered']['ptr'],banks['displaced']['ptr'])
        self.data=banks['registered']
        self.negative=copy.copy(self)
        self.negative.data=banks['displaced']

    def ordinary(self,packed,x):
        # No W study includes this branch. Its shape is required for Fields.
        # Deliberately leave it undefined, so accidental use raises.
        return NeverOrdinary(len(x['target']))

    def predict(self,strings,packed,native,base,rows,cols,fold):
        sources={}
        for name,holder in [('registered',self),('displaced',self.negative)]:
            z,i,j=holder.evidence(strings,packed,native)
            np.testing.assert_array_equal(i,rows);np.testing.assert_array_equal(j,cols)
            sources[name]=z
        fields={}
        for name,(bank,rep)in SLOTS.items():
            z=sources[bank].get(rep)
            check(z.shape==(len(rows),63)and np.isfinite(z).all(),'W graph columns')
            fields[name]=z
        payload={}
        for name in ACTIVE:
            a=fields[name]
            out=[]
            for j in ([fold]if fold is not None else list(range(4))):
                key=f'f{j}__reported__'+name
                left=np.einsum('ij,j->i',a,self.weights[key+'_raw'],dtype='d',optimize=False)
                right=np.einsum('ij,j->i',base,self.weights[key+'_known'],dtype='d',optimize=False)
                out.append(left-right)
            v=np.zeros_like(native,'f');v[rows,cols]=np.stack(out).mean(0)
            check(np.isfinite(v).all()and not v[native<0].any(),'Invalid source residual')
            payload['w_'+name]=v
        return payload

class NeverOrdinary:
    def __init__(self,count):self.count=count
    def __len__(self):return self.count
    def reshape(self,*args):raise RuntimeError('No W ordinary retrieval was fitted')

class Runtime(paired.Runtime):
    def __init__(self,*args,wide_model,wide_receipt,signed,**kw):
        super().__init__(*args,**kw)
        self.w=Historical(self,wide_model,wide_receipt,signed)
    def values(self,strings,packed,native,known,held_fold=None,arms=graph.ARMS):
        motions,trace=super().values(strings,packed,native,known,held_fold,arms)
        i,j,base,_=trace
        extra=self.w.predict(strings,np.ascontiguousarray(packed),native,base,i,j,held_fold)
        check(not set(motions).intersection(extra),'Motion collision')
        return {**motions,**extra},trace

