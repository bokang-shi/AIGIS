"""Read-only preference scores on measured original development positions.

This independent diagnostic runs only after blinded orders and candidate
addresses have been sealed. Fitting and ranking never load its results.
"""
from sibling_attach18 import *
def evaluate():
 assert ON_CX3
 r=json.loads(TRACE.read_text());cfg=r['configuration']
 assert cfg['code']==sha(HERE/'sibling_attach18.py')and cfg['outcomes']==0
 assert all(sha(path)==r['files'][path.name]for path in (CANDIDATES,RAW))
 data=[check(v)for v in VIEWS]
 assert [item[2]for item in data]==cfg['solvers']
 file=BANK/'bank_later.npz'
 known=read(file,'pos','neg','ok')
 codes=np.sort(np.r_[known['pos'],known['neg']])
 assert len(codes)==31227 and np.diff(codes).min()>0
 q,t=np.divmod(codes,TGT)
 assert known['ok'][t].all()
 out=np.empty((len(q),len(VIEWS),len(GEOMETRY),len(VARIABLES)),'f2')
 for j,(grid,p,_)in enumerate(data):
  np.testing.assert_array_equal(np.flatnonzero(known['ok']),p['receptor'])
  where=np.searchsorted(p['receptor'],t)
  np.testing.assert_array_equal(t,p['receptor'][where])
  out[:,j]=grid[q,where]
 assert np.isfinite(out).all()
 blob=compressed(SIBLING/'analysis/measured_only.npz',q=q.astype('i4'),t=t.astype('i2'),fields=out)
 done('sibling_measured',[blob],code=sha(Path(__file__)),source=sha(TRACE),cells=len(q),benchmark=sha(file),
  role='Read-only after scoring. Never an input to training, nomination or ranking.')
 log('paired scores retained for measured-only evidence',len(q))
if __name__=='__main__':evaluate()

