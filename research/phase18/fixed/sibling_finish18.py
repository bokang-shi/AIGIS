"""Seal blind ordering and only then run a separate response diagnostic."""
from pathlib import Path
import subprocess,sys
if __name__=='__main__':
 for name in ('sibling_attach18.py','sibling_measured18.py'):
  subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name(name))],check=True)

