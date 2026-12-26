"""Recompute every donor address and retained outcome before calibration."""
from bench import *
import residual_fit18 as gp
from series_paths18 import digest
def replay(k,d,e,cert,*,load=False):
 note=gp.note(k);verified=json.loads(note.read_text())
 f=gp.packet(k);assert verified['files'][f.name]==sha(f)
 src=gp.coordinates(d,e,k);cfg=gp.config(k,src,cert)
 assert verified['configuration']==cfg and verified['signature']==gp.stamp(cfg)
 packet=read(f)if load else read(f,'ids','present','direct','names','methods','fields','signals')
 for label,tag in [('names',gp.OUTPUTS),('methods',gp.MODELS0),('fields',gp.FIELDS),('signals',gp.SUPPORT)]:
  assert tuple(packet[label])==tag
 np.testing.assert_array_equal(packet['present'],d['allowed'])
 np.testing.assert_array_equal(packet['ids'][:,:gp.HOLD],src)
 assert packet['ids'].shape==(N,gp.HOLD+gp.WIDTH)
 assert not np.any((packet['ids'][~d['allowed'],gp.HOLD:])>=0)
 validate(packet['ids'],d['ok'],pad=True)
 for h in range(4):
  proof=verified['panels'][str(h)]
  tr,q=gp.partition(d,k,h);n=len(tr)
  tr,y=gp.observation(tr,d,k,h)
  trial=gp.directory(k)/f'donors_{h}.npz'
  assert verified['files'][trial.name]==sha(trial)
  rec=read(trial)
  np.testing.assert_array_equal(rec['donor'],tr)
  np.testing.assert_array_equal(rec['recipient'],q)
  np.testing.assert_array_equal(rec['event'],np.flatnonzero(y))
  np.testing.assert_array_equal(rec['receptor'],np.flatnonzero(d['ok']))
  np.testing.assert_array_equal(rec['fold'],[k,h])
  assert proof['fit']==digest(tr.astype('i8'))and proof['query']==digest(q.astype('i8'))
  assert proof['groups']==digest(np.unique(d['groups'][tr]).astype('i8'))
  assert proof['patterns']==digest(np.unique(d['chemistry'][tr]).astype('i8'))
  assert proof['truth']==digest(y[:,d['ok']])and proof['without_measurements']==n-len(tr)
  assert 0<proof['permutation']['moved']<=len(tr)
  assert max(item['error']for item in proof['regression'].values())<1.e-7
  del y,rec
 if load:
  for field in ('prior','support','transport','context'):
   assert np.isfinite(packet[field]).all()and not packet[field][~d['allowed']].any()
  assert packet['transport'].shape==(*packet['ids'].shape,len(gp.MODELS0),len(gp.FIELDS))
 return packet,verified,sha(note)

