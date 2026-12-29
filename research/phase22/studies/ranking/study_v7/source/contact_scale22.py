"""Matched scaling follow-up to the first deep cross-attention result."""
from contact_fit22 import *
def deep(name):
    cfg=config('discovered')
    cfg.name=name
    if name in ('deep_none','repeat_none'):cfg.bio='none'
    if name=='deep_shuffle':cfg.bio='shuffle'
    if name=='deep_unary':cfg.net.update(cross=False)
    if name.startswith('repeat'):cfg.seed=29173
    if name=='deep_select':
        cfg.seed=29347
        cfg.weights=[.65,.78,1.1,.12,.1,.72,.95,.8,.015]
    if name not in ('deep_none','deep_shuffle','deep_unary','deep_select','repeat','repeat_none'):
        raise KeyError(name)
    return cfg
def issue():
    p=argparse.ArgumentParser();p.add_argument('exclusion');p.add_argument('names',nargs='+')
    a=p.parse_args()
    omit=list(map(int,a.exclusion.split('_')))
    torch.set_num_threads(min(4,int(os.environ['THREADS'])));torch.set_float32_matmul_precision('high')
    root=Path(os.environ['XVIII'])/'inputs/fixed'
    work=Path(os.environ['WORK'])/'phase17/input/measured.npy'
    d=corpus(root,work,omit,'cuda')
    official=Path(os.environ['XX'])/'results/admission/changes_A/ranked/orders.npz'
    ref=offers(d,official)
    dest=Path(os.environ['XXII'])/'results/ranking/contact'/os.environ['UNIT']
    dest.mkdir(exist_ok=True,parents=True)
    info=dict(source=sha(Path(__file__)),release=os.environ['REL'],attempts=a.names,verified={})
    record(dest/'campaign.json',info)
    for name in a.names:
        torch.cuda.reset_peak_memory_stats()
        train(d,deep(name),dest/name,ref)
        info['verified'][name]=sha(dest/name/'complete.json')
        record(dest/'campaign.json',info)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':issue()
