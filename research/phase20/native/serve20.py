"""Validated Independent and Joint inference on a freshly generated molecular prefix.

The private CPU engine is reconstructed from the original model releases.
Session does not read a declared test panel or require query identifiers. A
native fold other than the installed release must have its own matching weights.
"""
from pathlib import Path
from types import SimpleNamespace as State
from copy import copy
import os,sys
import numpy as np
from contract20 import check,sha,need,codec,legacy_module,read_request,inputs,select

SUPPORT='0426a28b3bc76e0301ca3421ff6b781aca77ce0191d5836c21e6f3ca8dfea3df'
JOINT='f8fa4b5adfd2444c'
FOREST='e9ed9c320cd21f457291e47365e4057b938479549a01bad8e7861147a262c61b'
HEADS={'active','weak','observed','conditional','residual','rank'}
OPERATION={'balanced':'registered_dominance_admitted','recovery':'registered_dominance'}

def joint_model(home,app):
    from library_policies19 import Forest
    folder=home/'releases'/JOINT
    manifest=folder/'SHA256SUMS'
    need(sha(manifest)[:16]==JOINT,'Invalid Joint release')
    for row in manifest.read_text().splitlines():
        h,name=row.split('  ',1)
        need(not Path(name).is_absolute()and '..'not in Path(name).parts,'Unsafe source path')
        check(folder/name,h)
    sys.path.insert(0,str(folder/'joint'))
    import renewed_library19 as library
    need(Path(library.__file__).resolve().parent==(folder/'joint').resolve(),'Incorrect Joint module')
    need(app.temporal.act.app.PROJECT==FOREST,'Model mismatch')
    forest=Forest(home/'inputs/joint/portable_service/fold0',FOREST,threads=app.threads)
    np.testing.assert_array_equal(forest.app.ok,app.service.model.codes[:-1]>=0)
    return forest,library

def joint(session,packet,orders):
    """Apply the supplied library once, after all independent molecular work."""
    if session._joint is None:session._joint=joint_model(session.runner.ROOT,session.app)
    forest,lib=session._joint
    return lib.infer(forest,packet.strings,packet,average_ordering=orders['average_ordering'],
                     skeleton=orders['graph'],distant=packet.distant,paired_distant=orders['paired_distant'],
                     include_confirmed=True)

def _components(z,packet,centre):
    state=z.state;d=state.detail;native=packet.native
    core=state.entry+d['graph']+(d['previous_delta']-d['additional'])
    calendar=.4*centre(native,core,z.time_scores)
    calendar[~state.eligible]=0.
    gate=np.where(d['protected_chemistry'][:,None],.4*packet.skeleton['neural_paired'],0.)
    graph=.4*packet.skeleton['anonymous']
    wide=.4*packet.skeleton['w_typed']
    initial=state.entry+d['graph']
    admission=d['previous_delta']+calendar
    placement=d['previous_delta']+(d['study']+calendar)
    return {'graph':(initial+(admission+graph),state.utility+(placement+graph)),
            'paired':(initial+((admission+graph)+gate),state.utility+((placement+graph)+gate)),
            'registered':(initial+((admission+graph)+gate),state.utility+(((placement+graph)+gate)+wide))}

def validate(packet,orders,ok):
    ids=packet.native;n=len(ids)
    need(ids.shape==(n,72)and ids.dtype.kind in 'iu'and ids.min()>=-1 and ids.max()<len(ok),
         'Unexpected nomination shape')
    live=ids>=0
    need(ok[ids[live]].all()and (live.sum(1)>=10).all(),'Invalid nominees')
    by_row=np.sort(ids,1)
    need(not ((np.diff(by_row,axis=1)==0)&(by_row[:,1:]>=0)).any(),'Repeated nominees')
    need(packet.fp.shape==(n,5,256)and packet.fp.dtype==np.uint8,'Unexpected molecular views')
    need(packet.blocked.shape==(n,)and packet.blocked.dtype==bool,'Expected identity alert')
    need(set(packet.raw)==HEADS and all(v.shape==ids.shape and np.isfinite(v[live]).all()for v in packet.raw.values()),
         'Invalid response evidence')
    np.testing.assert_array_equal(orders['high'],packet.primary)
    for name,x in orders.items():
        need(x.shape==(n,10)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<len(ok)and ok[x].all(),
             'Outside target universe for '+name)
        need((np.diff(np.sort(x,1),1)>0).all(),'Duplicate target in '+name)
        if name.startswith('registered_'):
            np.testing.assert_array_equal(x[packet.blocked],orders['graph'][packet.blocked])
    np.testing.assert_array_equal(orders[OPERATION['balanced']][:,:5],orders[OPERATION['recovery']][:,:5])

class Session:
    """Run an installed private fold-zero stack and optionally its Joint extension.

    For future molecules the upstream and optional compact models ensemble all
    four roles. The installed Phase XVII baseline and review remain the signed
    fold-zero installation in either mode. Held mode is diagnostic only.
    """
    def __init__(self,config):
        need(__debug__ and np.__version__=='2.4.6','Unexpected runtime')
        mode=config.mode if hasattr(config,'mode')else config.get('mode','frozen')
        role=config.fold if hasattr(config,'fold')else config.get('fold')
        threads=config.threads if hasattr(config,'threads')else config.get('threads',3)
        need(mode in ('frozen','held'),'Unknown model selection')
        need((mode=='frozen'and role is None)or(mode=='held'and role==0),'This engine is the signed fold-zero installation')
        need(type(threads)is int and 1<=threads<=24,'Invalid CPU allocation')
        policy=config.get('local_policy','historical') if isinstance(config,dict) else getattr(config,'local_policy','historical')
        need(policy=='historical' or (mode=='held' and policy=='prior'),'Invalid control for the installation')
        self.fold=role;self.mode=mode;self.threads=threads
        self.runner=r=legacy_module('raw_finish19',SUPPORT)
        self.torch=r.torch
        self.limits=r.threadpool_limits(limits=1,user_api='blas')
        self.release=r.load_release()
        self.app=self.release.load(self.threads,False)
        self.torch.set_num_threads(self.threads)
        if role is not None:
            from held20 import engine_factory
            self.engine=engine_factory(r,self.app.raw,self.threads,role,policy=policy)
        else:
            self.engine=r.Receiver(self.app.raw,self.threads)
        self.model=r.stages(self.app,self.engine)
        if role is not None:
            review=self.engine._refinement
            need(review.primary is self.engine.model,'Replaced model')
            need(review.secondary.transfer.local is None,'Unexpected local fit in secondary')
            np.testing.assert_array_equal(review.primary.history.fp,review.secondary.history.fp)
            need(not np.any(review.secondary.history.fold==role),'Secondary bank contamination')
        self.footprint=getattr(self.engine,'audit',dict(scope='full_development_witness',
             eligible_for_scored_development=False))
        self.ok=self.app.service.model.codes[:-1]>=0
        self.axis=self.engine.axis.accession.to_numpy().astype(str)
        self._joint=None
        need(self.ok.shape==self.axis.shape==(2637,)and int(self.ok.sum())==2117,'Catalogue mismatch')
        need(not np.isin(self.axis[self.ok],['','None','nan']).any(),'Unidentified proteins')
    def process(self,ctx,*,role):
        """Execute a fresh panel. No fallback is allowed if any required input is missing."""
        from compact_service19 import centre
        need(inputs(ctx.smiles)==ctx.smiles,'Unexpected SMILES normalization')
        active=self.app.active
        inner=copy(self.model.base)
        need(inner.predictor is self.engine,'Cloned prediction stack')
        calibrator=self.engine._refinement.primary.calibrator
        inner.engine,tap=active.pair(inner.engine,calibrator,self.app.service,role,self.threads)
        need(self.engine.batch is None,'Run requests sequentially within a worker')
        self.engine.batch=ctx
        try:
            with self.torch.inference_mode():
                z=inner.predict(ctx.smiles,include_control=True)
                pkt,menus=active.unpack(z,tap,z.packed)
        finally:
            self.engine.batch=None
        np.testing.assert_array_equal(pkt.fp,ctx.batch.fp)
        validate(pkt,menus,self.ok)
        fp,ids,x,names,_,_=z.graph_inputs
        np.testing.assert_array_equal(fp,pkt.fp)
        np.testing.assert_array_equal(ids,pkt.native)
        need(len(names)==204 and x.shape==(204,len(fp),72),'Unexpected full feature schema')
        pkt.x=x.transpose(1,2,0)
        pkt.names=tuple(names)
        pkt.strings=list(ctx.smiles)
        pkt.similarities=z.state.similarities
        pkt.components=_components(z,pkt,centre)
        pkt.challenge=z.state.challenge
        pkt.legacy=z.legacy
        pkt.review=z.review
        pkt.role=role
        return pkt,menus
    def submit(self,prefix,*,role,limit=128):
        """Supply one library. Only Independent scoring is partitioned.

        The graph and W encoders own fixed 128-row workspaces. Reassemble
        these before constructing identities, peers or any Joint forecast.
        """
        need(type(limit)is int and 1<=limit<=128,'Graph service batch must be 1..128')
        n=len(prefix['fp'])
        need(n>0,'No molecules')
        if n<=limit:return self.process(codec.unpack(prefix),role=role)
        pieces=[self.process(codec.unpack(select(prefix,np.arange(i,min(i+limit,n)))),role=role)
                for i in range(0,n,limit)]
        records,menus=zip(*pieces)
        def stack(fields):
            first=fields[0]
            if isinstance(first,dict):
                need(all(v.keys()==first.keys() for v in fields),'Query-dependent schema')
                return {k:stack([v[k]for v in fields])for k in first}
            if isinstance(first,tuple):
                need(all(len(v)==len(first)for v in fields),'Query-dependent tuple')
                return tuple(stack(values)for values in zip(*fields))
            need(isinstance(first,np.ndarray)and all(len(v)==len(r.fp)for v,r in zip(fields,records)),
                 'Non-row packet field')
            value=np.concatenate(fields,axis=0)
            need(len(value)==n,'Incomplete packet')
            return value
        names=records[0].names
        need(all(r.role==role and r.names==names for r in records),'Unexpected model or feature names')
        fields=('native','fp','x','blocked','distant','primary','legacy','review','raw','similarities',
                'components','challenge','skeleton')
        packet=State(**{name:stack([getattr(v,name)for v in records])for name in fields},
                     role=role,names=names,strings=sum((r.strings for r in records),[]))
        need(packet.strings==prefix['input_smiles'].tolist(),'Lost query order at the panel boundary')
        np.testing.assert_array_equal(packet.fp,prefix['fp'])
        orders=stack(menus)
        validate(packet,orders,self.ok)
        return packet,orders
    def predict(self,prefix):
        if isinstance(prefix,(str,Path)):
            prefix,receipt=read_request(prefix)
            need(receipt['mode']==self.mode and receipt['fold']==self.fold,'Encoder and service roles differ')
        return self.submit(prefix,role=self.fold)
    def joint(self,packet,orders):
        return joint(self,packet,orders)
    def display(self,packet,ranked):
        """Attach local response evidence when available, never a binding probability."""
        need(ranked.shape==(len(packet.fp),10)and ranked.dtype.kind in 'iu'and ranked.min()>=0 and
             ranked.max()<len(self.ok)and self.ok[ranked].all(),'Invalid top ten')
        target=[]
        for i,row in enumerate(ranked):
            result=[]
            for position,t in enumerate(row):
                hits=np.flatnonzero(packet.native[i]==t)
                signal=None
                if len(hits):
                    need(len(hits)==1,'Duplicate target')
                    signal=float(packet.raw['conditional'][i,hits[0]])
                result.append(dict(rank=position+1,accession=self.axis[t],protein_index=int(t),
                                   conditional_margin=signal))
            target.append(dict(identity_alert=bool(packet.blocked[i]),targets=result))
        return target

