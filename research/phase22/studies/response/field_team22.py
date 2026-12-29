"""One independent historical CPU fit per lane, sharing the allocation by slot."""
import os,sys
from threadpoolctl import threadpool_limits
from field22 import fit
if __name__=='__main__':
    tag,configs,seed,epoch=sys.argv[1:]
    arm=configs.split(',')[int(os.environ['SLOT'])-1]
    with threadpool_limits(1,user_api='blas'):fit('amountA','frMapA',tag,arm,seed,epoch)
