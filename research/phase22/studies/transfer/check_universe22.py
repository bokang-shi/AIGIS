"""Compare the direct and factored logit on historical inputs, using test weights."""
from universe22 import *
def run():
    torch.set_num_threads(1)
    z=original(2020,-1)
    t=3072
    z.row=z.row[:t];z.donor=z.donor[:t];z.summary=z.summary[:t]
    # Inspect only forward transformations. Test parameters are not saved.
    proof={}
    for mode in ['complete','rewired','static']:
        torch.manual_seed(736949)
        model=[Model(mode).eval()for _ in SEEDS]
        result,stats=infer(z,model,mode)
        proof[mode]=stats
        if mode=='static':
            for h in (0,1,2,4):assert (result['ids'][:,h,:]==result['ids'][None,0,h]).all()
        if mode=='complete':ids=result['ids'][:,0,0]
        if mode=='rewired':assert np.mean(result['ids'][:,0,0]!=ids)>.01
        log('CHECKED',mode,stats)
    log('TEST RECORD',receipt(ROOT/'check_gateA.json',dict(pilot=sha(__file__),checks=proof,
                 program=sha(HERE/'universe22.py'),model=sha(HERE/'gate22.py'),fixtures=True)))
if __name__=='__main__':run()
