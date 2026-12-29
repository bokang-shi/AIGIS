"""Feature definitions shared by raw scoring and training.

The same active-weak contrast is applied either to the observed historical
carrier labels or their target-, source- and panel-width-matched rotation.
Relative terms use only receptors within a single query.
"""
import numpy as np
from contract20 import need
MODES=('presence','assigned','permuted')
ARMS=('reports',*MODES)
CHANNELS={'presence':(0,1),'assigned':(0,1,2,3),'permuted':(0,1,9,10)}
COLUMNS=(0,1,2,3,4,5,6,7,8,9,10)
def features(z,mode):
    """[molecule, receptor, channel, statistic] to a receiver feature matrix."""
    need(z.ndim==4 and z.shape[2:]==(12,11),'Expected historical carrier census')
    arms=CHANNELS['presence'if mode=='reports'else mode]
    # The training cache and fresh scanner both cast the same statistics to
    # float16 before this calculation. Exported models never see unrounded values.
    s=np.ascontiguousarray(z[:,:,arms,:],dtype='f4')
    a=s[:,:,0,:]
    b=s[:,:,1,:]
    columns=[s.reshape(*s.shape[:2],-1)]
    def add(*cols):
        columns.append(np.stack(cols,axis=-1))
    def offsets(x):
        rank=x[:,:,1]
        peak=x[:,:,7]
        similarity=x[:,:,4]
        return (rank-rank.min(1,keepdims=True),peak-peak.max(1,keepdims=True),
                similarity-similarity.max(1,keepdims=True),x[:,:,4]-x[:,:,5],
                x[:,:,4]-x[:,:,6],x[:,:,8]-x[:,:,0])
    add(*offsets(a),*offsets(b))
    add(a[:,:,0]-b[:,:,0],b[:,:,1]-a[:,:,1],a[:,:,4]-b[:,:,4],
        a[:,:,7]-b[:,:,7],a[:,:,10]-b[:,:,10])
    if len(arms)==4:
        pos=s[:,:,2,:];neg=s[:,:,3,:]
        add(*offsets(pos),*offsets(neg))
        add(*[pos[:,:,j]-neg[:,:,j]for j in (0,1,2,4,5,7,8,9,10)])
    x=np.concatenate(columns,axis=-1)
    need(np.isfinite(x).all(),'Non-finite carrier statistic')
    return np.ascontiguousarray(x)

def historical(z):
    """Unfitted highest signed carrier, and a signed-neighbourhood contrast."""
    s=z.astype('f4',copy=False)
    exposure=s[:,:,0]
    positive=s[:,:,2]
    negative=s[:,:,3]
    return dict(first_exposure=exposure[:,:,4],first_positive=positive[:,:,4],
                nearest_margin=positive[:,:,4]-.25*negative[:,:,4],
                excess_margin=positive[:,:,7]-.25*negative[:,:,7])

