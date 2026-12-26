"""Compare deployment behavior on CPU and GPU without external benchmark rows."""
import subprocess
from paths18 import *
dev=sys.argv[1];assert dev in ('cpu','cuda')
f=F/'acceptance'/('deploy_'+dev+'.json')
tag='portable_'+dev
if (J/(tag+'.json')).exists():verified(tag);sys.exit(0)
if not f.is_file():
 subprocess.run([sys.executable,'-B','-u',str(Path(os.environ['SRC'])/'tests/serve_calibrated.py'),str(f),'--device',dev],check=True)
doc=load(f)
assert doc['device']==dev and doc['verified_input_order'] and len(doc['examples'])==2
assert all(rec['provenance']['procedure']=='switch_breadth' for rec in doc['examples'])
done(tag,[f],counts=doc['counts'],seconds=doc['seconds'],release_sha=sha(Path(os.environ['SRC'])/'SHA256SUMS'))
