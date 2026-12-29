"""Matched experimental fits for a receptor-dependent mixture.

Reuse the approved material, split, optimizer, automatic suspension and
archives. Only the recorded model and objective callbacks differ.
"""
from types import FunctionType
import argparse
import extended_fit22 as prior
from conditioned_net22 import Conditioned,coupled,check

CASES={
 'contrast_aligned':('full',True),
 'contrast_permuted':('reassigned',True),
 'contrast_omitted':('off',False)}
EPOCHS=15

def bind(fn,**fields):
    return FunctionType(fn.__code__,dict(fn.__globals__,**fields),fn.__name__,fn.__defaults__,fn.__closure__)
def configuration(name):
    assignment,static=CASES[name]
    c=prior.settings('common')
    c.name=name
    c.net=dict(structured=static,experts=3,head=64)
    c.epochs=EPOCHS;c.lr=.00163;c.seed=151298;c.assignment=assignment
    c.weights=[.34,.49,.60,.30,.31,.08,.25]
    return c
def provenance():
    return dict(prior.provenance(),**{f:prior.sha(prior.HERE/f)for f in
             ('conditioned_net22.py','conditioned_fit22.py','conditioned_replay22.py')})
def launch(names):
    train=bind(prior.train,Report=Conditioned,objective=coupled,provenance=provenance)
    run=bind(prior.run,train=train,settings=configuration)
    run(names)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=list(CASES))
    a=p.parse_args()
    check()
    launch(a.names)
