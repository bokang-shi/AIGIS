"""PBS control arms for the learned compound and region experiment."""
from paths18 import *
import subprocess
assert SCOPE=='publication'
src=Path(os.environ['SRC'])
base=R/'workstation/registry/geometry/direct'
mf=R/'receipts/workstationPhysical1-d42e080092dae3b5.json'
assert sha(mf)=='d42e080092dae3b5d588c59abba62e646d0bff6362ca96c534251e784fd8dac9'
for key,val in load(mf).items():
 f=R/key;assert f.stat().st_size==val['bytes']and sha(f)==val['sha256']
arms=['weighted','permuted','global','random']
plan=[(bank,arm)for arm in arms for bank in ('common','prot0','family1')]+[('common','physical'),('common','shape_uniform')]
assert 1<=SLOT<=len(plan)
bank,arm=plan[SLOT-1];tag='pocketCX1';seed=81471
name='physical_'+tag+'_'+bank+'_'+arm
if (J/(name+'.json')).is_file():verified(name);sys.exit(0)
cmd=[sys.executable,'-B',str(src/'registry/geometry/direct/train_direct.py'),'--fit',bank,'--mode',arm,
     '--batch','768','--epochs','12','--seed',str(seed),'--release',tag]
env={**os.environ,'AIGIS_X18_ENGINE':str(src/'engine')}
stamp('command',cmd)
subprocess.run(cmd,env=env,check=True)
output=base/'runs'/tag/(bank+'_'+arm+'_'+str(seed))
receipt=output/'committed.json';meta=load(receipt)
assert meta['cfg']['mode']==arm and meta['cfg']['epochs']==12
files=[receipt]
for k,h in meta['files'].items():
 f=output/k;assert sha(f)==h;files.append(f)
done(name,files,fit=bank,mode=arm,seed=seed,wall=meta['wall'],vram_mib=meta['peak_reserved_MiB'])
