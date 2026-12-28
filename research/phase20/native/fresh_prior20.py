"""Reconstruct the primary witness and the 72-way acquisition terms from raw inputs.

This module binds no outcome records or archived reference requests.
The signed donor history is read at installation. Exact query aliases of
that history are disallowed before any score can be emitted.
"""
import numpy as np
from contract20 import need


from capture_rule20 import rankbase,pretransfer,corrections


def token(fp):
    need(fp.ndim==3 and fp.shape[1:]==(5,256)and fp.dtype==np.uint8,'Fingerprint contract changed')
    return fp[:,0].copy().view('V256').ravel()

def witness(batch,ids,learner):
    """Recover the unshrunk policy as well as its specific-witness decision."""
    from aigis.phase15.witness.retrieval import search
    from aigis.phase15.witness.features import candidates,families
    from aigis.phase15.witness.messages import MessageBank
    from aigis.phase15.witness.policy import correction_terms,accept
    from aigis.phase15._stack.nominations import top14
    his=learner.history
    need(not np.isin(token(batch.fp),learner.donors).any(),'Historical alias')
    need(not np.any(batch.bank),'Only the later clock is supported')
    neighbors=search(batch,his)
    panel=families(candidates(batch,his,neighbors,supply=top14,forced_ids=ids),his)
    np.testing.assert_array_equal(panel.ids,ids)
    message=MessageBank(his,'cpu',neighbors[0].ids).messages(batch,panel)
    predictions={k:v.predict(panel,message)for k,v in learner.readers.items()}
    estimates=learner.trees.predict(panel)
    terms=correction_terms(batch,his,panel,estimates,predictions)
    entry,front,_=accept(batch,panel,terms,learner.policy)
    margins=np.zeros_like(entry)
    margins[panel.valid]=estimates['margin_response']
    scores=np.stack((entry,front),-1).astype('f')
    scores[~panel.valid]=-1.e4
    coef=learner.policy[1]
    unshrunk=sum(np.float32(coef[k])*z for k,z in terms.items() if k in coef)
    adjustment=np.zeros_like(entry)
    adjustment[panel.valid]=(unshrunk-scores[:,:,1][panel.valid]).clip(-4.,4.)
    return scores,margins,adjustment,panel.fields['count_pos'],panel.fields['distant_neg']


class Capture:
    """One pending molecule batch per receiver. No cross-request averaging."""
    def __init__(self,receiver,witness,local,studies,other,*,excess=None,threshold=None):
        self.receiver=receiver
        self.witness=witness
        self.local=local
        self.studies=studies
        self.other=other
        self.excess=excess
        self.threshold=threshold

    def apply(self,batch,slate,history,source):
        from aigis.phase17.local import inputs,design
        from aigis.phase16.evidence import corrections as changes,predict_locals
        ctx=self.receiver.batch
        need(ctx is not None and history is self.witness,'Unexpected witness object')
        np.testing.assert_array_equal(ctx.batch.fp,batch.fp)
        ids=slate.ids[:,:46]
        valid=ids>=0
        z=inputs(batch,source)
        scores,margin,shift,count,negative=witness(batch,ids,history)
        support=history.history.support
        delta=changes(z,predict_locals(z,support,self.local.models,self.local.threads))
        middle=design(z,ids,scores,margin,support,delta)
        signed=self.other.lookup(batch,ctx.graph,ctx.text,ids)
        matrix=np.zeros((*ids.shape,32),'f')
        matrix[:,:,:2]=scores.clip(-100,100)
        matrix[:,:,3:12]=signed.clip(-24,24)
        matrix[:,:,12:26]=middle
        matrix[:,:,26]=count
        matrix[:,:,27]=negative
        matrix[:,:,28]=np.arange(46)>=32
        matrix[:,:,29]=count*batch.article[:,None]
        matrix[:,:,30]=negative*batch.article[:,None]
        matrix[:,:,31]=shift
        np.clip(matrix[:,:,26:],-24.,24.,out=matrix[:,:,26:])
        matrix[~valid]=0.
        need(np.isfinite(matrix).all(),'Nonfinite prior design')
        full=np.einsum('ijk,rk->ijr',matrix,self.other.coef)
        sample=dict(specific_witness=scores,raw_model_response=margin,raw_count_pos=count,
                    raw_distant_neg=negative,original=full,neighbor=signed,shift=shift,
                    neighbour_delta=np.einsum('ijk,rk->ijr',matrix[:,:,3:12],self.other.coef[:,3:12]))
        return full,sample

    def anchor(self,slate,article,heads,donor,study,full,sample):
        from aigis.phase17.calibration import blend,recipe
        ids=slate.ids
        valid=ids>=0
        prior=rankbase(ids[:,:46],full[:,:,0],full[:,:,1])
        mass,cycle=self.studies.consume(ids)
        left,right=blend(slate,heads,*recipe('independent'))
        ctx=self.receiver.batch
        surprise=np.zeros_like(left) if self.excess is None else self.excess(ctx,slate)
        ordinal=np.zeros_like(left) if self.threshold is None else self.threshold(ctx,ids)
        raw=pretransfer(ids,slate.field,heads,(left,right),prior,mass,surprise)
        moved=corrections(raw,valid,slate.field('support'),study,ordinal,cycle)
        return moved['entry'],moved['utility']
