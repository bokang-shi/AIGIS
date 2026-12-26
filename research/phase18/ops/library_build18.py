"""Package the joint library extension on top of verified private broad prediction."""
from paths18 import *
import subprocess,shutil
assert SCOPE=='publication'and not LOCAL
os.umask(0o077)
src=Path(os.environ['SRC']);rel=os.environ['REL']
parent=R/'publication/bundles'
bro='broad-a1e9de54bdcbae38'
pin='3285f623d301c40c477ef714b4b0f334158b3c54a00c9a65ebadc9f75174cfb3'
assert sha(parent/bro/'manifest.json')==pin
bundle=parent/('library-'+rel);stage=bundle.with_name(bundle.name+'.stage')
tag='package_library_'+rel
if (J/(tag+'.json')).is_file():verified(tag);sys.exit(0)
members={'code/broad_joint.py':'broad_joint.py','predict_library.py':'ops/predict_library18.py','README.md':'ops/PRIVATE_LIBRARY.md',
 'tests/biology_fixtures.tsv':'tests/biology_fixtures.tsv'}
for k in ('evaluation/joint_broad_service18.py','evaluation/joint_broad_identity18.py'):members['code/'+k]=k
env={k:v for k,v in os.environ.items()if k not in {'RUN','WORK','BIO','LAST','EXP','OLD','AIGIS_RESOURCES','SRC','SCR','PYTHONPATH','AIGIS_X18_SCOPE'}}
def launch(folder,*args):
 cmd=[sys.executable,'-IB',str(folder/'predict_library.py'),'--threads',str(TH),*args]
 child=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,text=True,check=True)
 return child.stdout.splitlines()[-1]
if not bundle.exists():
 stage.mkdir(parents=True,exist_ok=True);files={}
 for key,k in members.items():
  p=src/k;f=stage/key;f.parent.mkdir(parents=True,exist_ok=True)
  if not f.is_file():shutil.copyfile(p,f)
  assert sha(p)==sha(f)
  files[key]=dict(sha256=sha(f),bytes=f.stat().st_size)
 assert {x.relative_to(stage).as_posix()for x in stage.rglob('*')if x.is_file()}-{'manifest.json'}==set(members)
 write(stage/'manifest.json',dict(files=files,broad=bro,broad_sha256=pin,build=rel,experimental=True,scope='Joint Prediction, post-2023 screened development'))
 inspect=json.loads(launch(stage,'--self-test'));assert inspect['rows']==7 and inspect['eligible']==5
 assert len(inspect['profiles'])==3
 stamp('Raw checks',inspect)
 write(F/'package'/('library-'+rel+'-pre.json'),inspect)
 stage.rename(bundle)
inspect=load(F/'package'/('library-'+rel+'-pre.json'))
check=launch(bundle,'--check');assert str(inspect['verified'])in check
out=F/'package'/('library-'+rel+'-cpu.json')
write(out,dict(root=bundle.relative_to(R).as_posix(),manifest=sha(bundle/'manifest.json'),probe=inspect,after_move=check))
done(tag,[out,bundle/'manifest.json'],tested=7,verified=inspect['verified'])

