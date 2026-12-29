"""Five new seeds on the two previously examined BioSNAP cold splits."""
import sys
from pathlib import Path
import history_sets20 as h
import history_read20 as a

h.SEEDS=(411341,520577,770473,868663,954851)
h.LOCATION=h.LOCATION.parent/'history_repeat'
a.DEST=h.LOCATION/'review'

def main(tags):
    assert set(tags)<=set(['drug','protein']) and len(set(tags))==len(tags)
    a.validate()
    h.torch.set_num_threads(2)
    h.torch.set_num_interop_threads(1)
    h.torch.set_float32_matmul_precision('highest')
    h.torch.cuda.set_per_process_memory_fraction(.77)
    assert h.torch.cuda.is_bf16_supported()
    for tag in tags:
        for swapped in (False,True):
            z=h.data(tag,swapped)
            z.meta['replicate_driver']=h.sha(__file__)
            for seed in h.SEEDS:
                for arm in h.ARMS:
                    if swapped==(arm=='reassigned'):h.train(z,arm,seed,False)
            del z
            h.gc.collect()
            h.torch.cuda.empty_cache()
        for seed in h.SEEDS:
            for arm in h.ARMS:
                mark=h.LOCATION/tag/(arm+'_'+str(seed))/'card.json'
                assert a.old.get(mark)['plan']['meta']['replicate_driver']==h.sha(__file__)
        a.examine(tag)
        h.log('COMPLETED',tag)

if __name__=='__main__':
    with h.threadpool_limits(1):main(sys.argv[1:])
