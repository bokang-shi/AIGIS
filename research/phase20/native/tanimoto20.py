"""Direct maximum Morgan Tanimoto without round-trip through float32 Dice.

No effect on five-view ranking, nearest-neighbour IDs or role selection.
The exact numerator and denominator come from the installed first bit plane.
"""
import numpy as np
from contract20 import need
def nearest(rapid,reference,fp,threads):
    n,bank,mass=reference
    need(bank.shape[0]==mass.shape[0]==5 and fp.ndim==3 and fp.shape[1:]==(5,256),
         'Require five packed views')
    need((fp[:,0].any(1)).all(),'Missing primary fingerprint')
    _,score=rapid.search((n,bank[:1],mass[:1]),np.ascontiguousarray(fp[:,:1]),
                         1,nt=threads,each=False,dice=False)
    s=np.ascontiguousarray(score[:,0,0])
    need(s.shape==(len(fp),)and s.dtype==np.float32 and np.all((s>=0)&(s<=1)),
         'Invalid proximity')
    return s
