"""Repair the three contracted assignments that shared output addresses.

The original evidence stays in place. No shared result is used for these
three assignments, even if the individual epoch receipt passes. Verify
every other early fit before the complete locked comparison.
"""
import os,sys
from threadpoolctl import threadpool_limits
import lens22 as model
import lens_read22 as reader

REBUILD=(('pooled',707717),('base',820957),('chemical',987613))
def validate(address,tag):
    a,s=address
    got=reader.read((tag,a,s,22))
    print('VERIFIED',tag,a,s,got[-1],flush=True)

if __name__=='__main__':
    i=int(sys.argv[1])-1
    assert i in range(3)
    address=REBUILD[i]
    for a in list(('context','pooled','base','chemical','reassigned','silent'))[i::3]:
        validate((a,460411),'lensA')
    try:
        validate(address,'lensA')
    except Exception as err:
        print('QUARANTINE',address,repr(err),flush=True)
    with threadpool_limits(1,user_api='blas'):
        model.fit('amountA','frMapA','lensRecovery',*address,22)
    validate(address,'lensRecovery')
