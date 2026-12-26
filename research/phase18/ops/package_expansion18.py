"""Build and test a separate, movable private extension to the pinned base."""
from paths18 import *
import subprocess,shutil
os.umask(0o077)
assert SCOPE=='publication'
src=Path(os.environ['SRC']);release=os.environ['REL']
base=R/'publication/bundles/independent-b510676ae657cfe9'
bundle=base.parent/('expansion-'+release);partial=bundle.with_name(bundle.name+'.stage')
tag='package_expansion_'+release
if (J/(tag+'.json')).exists():verified(tag);sys.exit(0)
assert sha(base/'manifest.json')=='cec5d5e627a43f5d574f6f345c0579255efe141b909c98c49117acd4c020413b'
def freeze():
 partial.mkdir(parents=True,exist_ok=True,mode=0o700)
 files={}
 members={'predict_expansion.py':src/'ops/predict_expansion18.py','README.md':src/'ops/PRIVATE_EXPANSION.md',
   'code/discovery.py':src/'discovery.py'}
 for item in ('delivery/contact_votes.py','bridges/live.py'):
  path='registry/geometry/'+item
  members['code/'+path]=src/path
 record=R/'receipts/workstationNominate1-01594d2acb4ca792.json'
 assert sha(record)=='01594d2acb4ca7929eb964f85377e9f370d677710cce1747dcb150dfc293bc25'
 assets=json.loads(record.read_text())
 assert len(assets)==4
 for key,entry in assets.items():
  assert key.startswith('workstation/registry/geometry/')and key.endswith(('common.json','common.npz'))and sha(R/key)==entry['sha256']
  members[key.removeprefix('workstation/')]=R/key
 for k,p in members.items():
  f=partial/k;tmpfile=tmp(f);shutil.copyfile(p,tmpfile);assert sha(p)==sha(tmpfile)
  tmpfile.replace(f);files[k]=dict(sha256=sha(f),bytes=f.stat().st_size)
 assert {p.relative_to(partial).as_posix()for p in partial.rglob('*')if p.is_file()}-{'manifest.json'}==set(members)
 write(partial/'manifest.json',dict(build=release,mode='Independent Prediction with expanded proposals',base=base.name,base_sha256=sha(base/'manifest.json'),files=files))
def run(folder):
 cmd=[sys.executable,'-I','-B',str(folder/'predict_expansion.py'),'--base',str(base),'--self-test','--threads',str(TH)]
 env={k:v for k,v in os.environ.items()if k not in {'RUN','WORK','BIO','LAST','EXP','OLD','AIGIS_RESOURCES','SRC','PYTHONPATH','AIGIS_X18_SCOPE'}}
 result=subprocess.run(cmd,env=env,cwd=os.environ['TMPDIR'],stdout=subprocess.PIPE,text=True)
 print(result.stdout,flush=True);result.check_returncode()
 info=json.loads(result.stdout.strip().splitlines()[-1])
 assert info['self_test']and info['members']==2 and info['device']=='cpu'
 assert info['scorer']=='AIGIS-18-Candidates-3f2a4946b0154b4471'
 assert [r['records']for r in info['checks']]==[315,309] and [r['offaxis']for r in info['checks']]==[211,236]
 return info
if not bundle.is_dir():
 freeze();first=run(partial);partial.rename(bundle)
else:first=run(bundle)
second=run(bundle);assert first['checks']==second['checks']
f=F/'package'/('expansion-'+release+'-cpu.json')
write(f,dict(root=bundle.relative_to(R).as_posix(),manifest_sha256=sha(bundle/'manifest.json'),
 base_sha256=sha(base/'manifest.json'),probe=first,after_move=second))
done(tag,[f,bundle/'manifest.json'],mode='cpu',verified=first['verified'])
