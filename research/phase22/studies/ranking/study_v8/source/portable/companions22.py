"""Fill the next positions with historically co-active biological partners.

The aggregate ledger is a table of directed master-axis receptor pairs.
Each row is already ordered by its retrospective corroboration score.
The first target, all blocked rows and the order of surviving unaffected
targets remain fixed. The caller provides the per-query safety mask.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np
def load(path,digest):
    p=Path(path)
    if sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('companions ledger digest')
    with np.load(p,allow_pickle=False)as file:
        x=file['companions']
    if x.ndim!=2 or x.dtype.kind!='i'or x.shape[0]!=2637:raise ValueError('ledger shape')
    if not np.all((x>=-1)&(x<len(x)))or np.any(x==np.arange(len(x))[:,None]):raise ValueError('partner identity')
    if np.any((x[:,:-1]<0)&(x[:,1:]>=0)):raise ValueError('ledger padding')
    for row in x:
        y=row[row>=0]
        if len(y)!=len(np.unique(y)):raise ValueError('repeated partner')
    return x
def issue(orders,enabled,companions):
    n=len(orders)
    if orders.shape!=(n,10)or orders.dtype.kind not in 'iu':raise ValueError('ten receptor IDs per row required')
    if enabled.shape!=(n,)or enabled.dtype!=bool:raise ValueError('missing eligibility mask')
    if np.any(orders>=len(companions))or np.any(orders<0):raise ValueError('receptor index')
    if np.any(np.diff(np.sort(orders,1),axis=1)<=0.):raise ValueError('a repeated target')
    out=orders.copy()
    for i in np.flatnonzero(enabled):
        first=orders[i,0]
        partners=companions[first,:2]
        if partners[0]<0:continue
        values=list(dict.fromkeys([int(first),*partners[partners>=0].tolist(),*orders[i,1:].tolist()]))
        out[i]=values[:10]
    return out
