"""Readout-only extraction of development pair statistics, after shape registration.

This file is never imported by an evidence builder or a training program.
The order and observed status of these positions cannot enter ranking.
"""
from spatial_attach18 import *
def main():
 assert ON_CX3
 begin=time.time();meta=json.loads(TRACE.read_text());assert meta['labels']==0
 assert meta['configuration']['code']==sha(HERE/'spatial_attach18.py')
 assert meta['files'][MERGE.name]==sha(MERGE)and meta['configuration']['matrix']==sha(VALUES)
 z,parent=verify_basis()
 all0=[checked(k,parent)for k in KEYS]
 bank0=BANK/'bank_later.npz';d=read(bank0,'pos','neg','ok')
 cells=np.sort(np.r_[d['pos'],d['neg']])
 assert len(cells)==31227 and np.diff(cells).min()>0
 q,t=np.divmod(cells,TGT)
 query=all0[0][0]
 use=np.isin(q,query['query'])
 q,t=q[use],t[use]
 positions=np.searchsorted(query['query'],q)
 np.testing.assert_array_equal(query['query'][positions],q)
 out=np.zeros((len(q),len(KEYS),2,len(NAMES)),'f2')
 contexts=np.zeros((len(q),len(KEYS),len(CUES)),'f')
 for k,(frame,matrix,key)in enumerate(all0):
  assert key==meta['configuration']['search'][k]
  np.testing.assert_array_equal(frame['query'],query['query'])
  np.testing.assert_array_equal(frame['receivers'],query['receivers'])
  lookup=channel(frame['receivers'])
  for sign in range(2):
   ix=lookup[t+sign*TGT];valid=ix>=0
   out[valid,k,sign]=matrix[positions[valid],ix[valid]]
  contexts[:,k]=frame['context'][positions]
 address=read(MERGE,'support')
 support=address['support'][t]
 assert np.isfinite(out).all()and np.isfinite(contexts).all()
 output=FULL/'analysis/measured_only.npz'
 compressed(output,q=q.astype('i4'),t=t.astype('i2'),values=out,context=contexts,support=support,keys=np.array(KEYS))
 done('spatial_measured',[output],source=sha(Path(__file__)),index=sha(TRACE),bank=sha(bank0),basis=parent,
   seconds=time.time()-begin,observed=int(len(q)),total=len(cells),
   role='Readout after all feature and nomination archives were sealed. No fitting code consumes this archive.')
 log('registered measured-only display',len(q))
if __name__=='__main__':main()
