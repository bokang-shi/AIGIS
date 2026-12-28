"""Numerical diagnostic: split only the molecular ensemble stage on the CPU.

Every request still constructs both panels from scratch. There is no source
of candidates other than the current molecular payload, the same signed
historical bank and the same two checked stacks. No model weights are edited.
"""
from copy import copy
from pathlib import Path
import numpy as np
import deterministic20 as baseline
from contract20 import check, need, codec

ENSEMBLE = 'b4f9dab502da2bf76130642822355804eeddbbfbc1aaae046ee90265e3385ed4'
SLATES = 'da5b7b81fd384b9d32d9b39908d9d797dcfaf7538979b0f6cc9b37a6094ce015'
STACK = 'a2f237ef4159abd2904beaefac966c257dd161c9528797c083c22ebd2f765995'
REVIEW = 'b00b3c2ba1178c7704173bb964c731e087511f1dda8c9c7c47f8d6b5de501705'

def one_at_a_time(call, models, packed, graph, language, eligible, device):
    """Retain a leading dimension of one through every trained module."""
    n=len(packed)
    need(0<n<=128 and len(graph)==len(language)==n,'Invalid input batch')
    parts=[]
    for i in range(n):
        s=slice(i,i+1)
        res=call(models,packed[s],graph[s],language[s],eligible,device)
        need(tuple(res)==tuple(models),'Model outputs reordered')
        parts.append(res)
    result={}
    for key in models:
        # A model family returns mean mass, six z scores, and two deviations.
        rows=[record[key]for record in parts]
        need(all(len(v)==3 for v in rows),'Unexpected summary schema')
        columns=[]
        for members in zip(*rows,strict=True):
            need(all(v.shape[0]==1 and v.shape==members[0].shape and v.dtype==members[0].dtype
                     and np.isfinite(v).all()for v in members),'Inconsistent model outputs')
            columns.append(np.concatenate(members,axis=0))
        result[key]=tuple(columns)
    return result

class Projected:
    """Equivalent to Stack._panel with singleton model summaries."""
    def __init__(self,stack):
        from aigis.phase17 import stacked, slates, ensemble
        check(ensemble.__file__,ENSEMBLE,lf=True)
        check(slates.__file__,SLATES,lf=True)
        check(stacked.__file__,STACK,lf=True)
        need(type(stack)is stacked.Stack and str(stack.device)=='cpu','Use original CPU weights')
        self.stack=stack
        self.transfer=stack.transfer
        self.calibrator=stack.calibrator
        self.threads=stack.threads
        self.history=stack.history
        self.models=stack.models

    def _panel(self, batch, graph, language, *, supply=None, neighbors=None):
        from aigis.phase15.witness.history import Candidates
        from aigis.phase17.ensemble import outputs
        from aigis.phase17.slates import stitched
        need(isinstance(batch,Candidates) and np.all(batch.t>=0)
             and self.history.eligible[batch.t].all(),'Ineligible or invalid input batch')
        result=one_at_a_time(outputs,self.models,batch.fp,graph,language,
                             self.history.eligible,self.stack.device)
        slate=stitched(batch,self.history,neighbors,result,supply=supply)
        return slate,self.calibrator.score(slate,threads=self.threads)

def twins(original, factory=Projected):
    from aigis.phase17 import panel_review
    check(panel_review.__file__,REVIEW,lf=True)
    need(type(original)is panel_review.PanelReview and original.rerank is True,
         'Expected the registered two-bank review')
    stage=copy(original)
    stage.primary=factory(original.primary)
    stage.secondary=factory(original.secondary)
    return stage

class Session(baseline.Session):
    """Experimental diagnostic. Explicitly keep this separate from the strict API."""
    def __init__(self,config):
        super().__init__(config)
        self.engine._refinement=twins(self.engine._refinement)

    def predict(self,inputs):
        need(isinstance(inputs,dict)and set(inputs)==codec.SCHEMA,'Unrecognized molecular payload')
        words=inputs['input_smiles'].tolist()
        baseline.check_smiles(words)
        packet,orders=self.submit(inputs,role=None)
        np.testing.assert_array_equal(packet.fp,inputs['fp'])
        need(words==packet.strings and packet.role is None,'Changed molecular order')
        return packet,orders

OPERATION=baseline.OPERATION
bridge=baseline.bridge
ALGORITHM='direct-morgan-cpu-ensemble-singleton-v1'
