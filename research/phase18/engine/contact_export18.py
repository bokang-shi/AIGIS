"""Export reference-only chemistry for the optional 2023 structural head."""
from atlas18 import confirmed,CONFIRM,QUALIFIED,BANK,PRIVATE,active_bank
from paths18 import Path,sha,read,save,write,np,stamp
CAL='c2e832206428555a3a789038e4b2a3eb70e559fb25c4acbca3d6d7a45ca2db87'
def run():
 v,ix=confirmed()
 f=PRIVATE/'publication/results/atlas/offaxis/strict_calibration.npz'
 assert sha(f)==CAL
 z=read(f,'bg','donors','source','population')
 assert np.array_equal(z['source'],ix)
 d=z['donors'];idx=np.r_[0,np.flatnonzero(np.diff(v['recipient']))+1]
 assert np.array_equal(v['recipient'][idx],d)and np.all(np.diff(d)>0)
 a=active_bank()
 out=PRIVATE/'publication/models/biology/contact.npz'
 data=dict(fp=v['fp'],keys=v['neutral'].astype('U14'),entity=v['entity'],frequency=v['frequency'],
           starts=idx,donors=d,axis_sha256=v['axis_sha256'],support=a,bg=z['bg'],population=z['population'])
 if out.exists():
  q=read(out);assert set(q)==set(data)and all(np.array_equal(q[k],v)for k,v in data.items())
 else:save(out,**data)
 recipe=dict(sha256=sha(out),inputs=dict(chemistry=BANK,review=QUALIFIED,validation=CONFIRM,background=CAL),
  task='Independent Prediction',cutoff='2023-12-31',source=sha(Path(__file__)),n_pairs=len(data['entity']),n_receptors=len(d),
  n_ligands=len(data['fp']),excludes='held receptor, family and early-date tasks',tested_on='2024-25 patent development only')
 write(out.with_suffix('.json'),recipe);stamp(sha(out),out)
if __name__=='__main__':run()
