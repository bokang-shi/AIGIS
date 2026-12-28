"""Simulation for all-ten challenges, conditional on available peer identities."""
import numpy as np
from series_depth19 import apply
from series_rate19 import sources,rerank

def draws(x,t,bank,replicates=24):
    local=bank['local']
    far=bank['distant']
    whole=bank['whole']
    limit=np.minimum(local[0],far[0])
    for i in range(replicates):
        rng=np.random.default_rng(26487261+i)
        for name,(n,v),k in [('mixed',whole,local[0]),('near',local,limit),('far',far,limit)]:
            hit=np.zeros_like(k)
            valid=k>=3
            hit[valid]=rng.hypergeometric(v[valid],n[valid]-v[valid],k[valid])
            yield name+str(i),apply(x,t,'contest',count=k,win=hit)

def candidates(x,t):
    bank=sources(x,t)
    output={}
    for key in bank:
        output[key]=rerank(x,t,key,cached=bank)
        output[key+'_sign']=rerank(x,t,key,cached=bank,signed=True)
    return output,bank
