"""A history-dependent assay preference between any two receptor candidates.

No compound lookup, measured-address indicator or query-set prior enters
the operator. The graph and response inputs are conditional sign logits.
The first can be trained on unpaired molecules and the second is a historical
paired specialist. The two directions of a prior contest count separately.
"""
import numpy as np

def historical(address,counts,size,first,second):
    key=np.asarray(first,dtype='i8')*int(size)+np.asarray(second,dtype='i8')
    index=np.searchsorted(address,key).clip(max=len(address)-1)
    a,b=np.moveaxis(counts[index,1:3],-1,0)
    match=address[index]==key
    return np.where(match,a,0),np.where(match,b,0)

def contrast(graph,paired,up,down,rule='repeated'):
    # The two logits are differences in identical first-minus-second
    # orientation. No directions are inferred for absent measurements.
    n=np.minimum(up,down)
    if rule=='repeated':weight=.5*(n>=2)
    elif rule=='single':weight=.5*(n>=1)
    elif rule=='three':weight=.5*(n>=3)
    elif rule=='five':weight=.5*(n>=5)
    elif rule=='many':weight=.5*(n>=10)
    elif rule=='observed':weight=.5*(up+down>=1)
    elif rule=='published':weight=.5*(up+down>=10)
    elif rule=='stable':weight=.5*np.minimum(1.,n/2.0)
    elif rule=='continuous':weight=.5*n/(n+2.)
    elif rule=='sparse':weight=.5*(n<2)
    elif rule=='blend':weight=.5
    elif rule=='specialist':weight=1.*(n>=2)
    elif rule=='graph':weight=0.
    elif rule=='paired':weight=1.
    else:raise KeyError(rule)
    return (1.-weight)*graph+weight*paired

def score_pair(graph,paired,first,second,address,counts,size):
    if graph.shape!=paired.shape or graph.shape[-1]!=2:raise ValueError('Two sign logits per candidate pair')
    if not np.isfinite(graph).all()or not np.isfinite(paired).all():raise ValueError('Non-finite evidence')
    u,d=historical(address,counts,size,first,second)
    return contrast(graph[...,0]-graph[...,1],paired[...,0]-paired[...,1],u,d)
