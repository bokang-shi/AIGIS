"""Freeze forecasting priors for single-molecule inference without development panels."""
from time_nominate18 import historical
from paths18 import *
def export():
 assert LOCAL and SCOPE=='publication'
 tag='time_for_service'
 if (J/(tag+'.json')).is_file():print(verified(tag)['files']);return
 prior,sources,risk=historical('cpu')
 verified('structure_nomination_history')
 hist=O/'spatial/historical.npz'
 assert sha(hist)=='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
 known=read(hist,'known')['known']
 np.testing.assert_array_equal(risk.numpy(),~known)
 x=prior['closed'].numpy()
 assert x.shape==known.shape==(20429,) and np.isfinite(x).all() and np.abs(x[~known].mean())<1e-4
 dest=M/'timeline/inference.npz'
 save(dest,closed=x,known=known,prior=np.array(sha(hist)))
 done(tag,[dest],models=sources,code={s:sha(Path(__file__).with_name(s+'.py'))for s in ['time_nominate18','time_evaluate18','time_release18']})
 print(sha(dest))
if __name__=='__main__':export()

