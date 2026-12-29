"""Transport of the grouped native prediction matrices between batch stages."""
from pathlib import Path
import hashlib,json,os,time
import numpy as np

HOME=Path(os.environ['XXII'])
OUT=HOME/'results/native'
MODEL=HOME/'models/native'
SCR=Path(os.environ['SCR'])/'native'
THREADS=int(os.environ['THREADS'])
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def signed(p,stamp):
    assert sha(p)==stamp,str(p)
    return json.loads(p.read_text())
def log(*values):
    print(time.strftime('%FT%TZ',time.gmtime()),*values,flush=True)
def save(p,**values):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.incomplete')
    with tmp.open('wb') as stream:np.savez_compressed(stream,**values)
    tmp.replace(p)
    return sha(p)
def note(p,what):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(what,indent=1,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(p)
    return sha(p)
def load(p,stamp,names=None):
    assert sha(p)==stamp,str(p)
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in (names or a.files)}
def read(unit,pin,k,train=('q','ids','x','y','fold','group','size','axis'),issue=('q','ids','x','base','axis','group')):
    d=OUT/unit
    summary=signed(d/'summary.json',pin)
    row=signed(d/f'fold{k}.json',summary['folds'][k])
    assert row['k']==k and not row['test_labels']
    root=SCR/unit/str(k)
    def pick(fname,fields):return load(root/fname,row['files'][fname],fields)
    t=pick('train.npz',train) if train else {}
    v=pick('issue.npz',issue)
    if train:
        assert not np.isin(t['q'],v['q']).any() and not np.isin(t['group'],v['group']).any()
        if 'axis' in t and 'axis' in v:np.testing.assert_array_equal(t['axis'],v['axis'])
        if 'ids' in t:
            for a in [t,v]:
                ids=a['ids']
                assert ids.shape[1]==112 and ids.min()>=0 and ids.max()<2117
                assert (np.diff(np.sort(ids),axis=1)>0).all()
        if 'y' in t:assert set(np.unique(t['y']))=={-1,0,1}
        if 'x' in t:assert np.isfinite(t['x']).all() and np.isfinite(v['x']).all()
    return t,v
def groups(g):
    _,i,n=np.unique(g,return_counts=True,return_inverse=True)
    return (1.+n[i.ravel()]/46.)**(-.55)
def provenance(source):
    d=Path(source).parent
    return dict(code={p.name:sha(p)for p in d.iterdir() if p.suffix in ('.py','.cpp')},
                job=os.environ['PBS_JOBID'],release=os.environ['REL'])
