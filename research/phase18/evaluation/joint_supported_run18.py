"""Launch the archived supported review in a clean Python interpreter.

The original breadth-only module occupies the parent source directory.
The full replay uses the newer module of the same name in supported_review/.
Import joint_supported_run18.api from inside that directory in a fresh process.
"""
from pathlib import Path
import subprocess,sys

def launch(*args):
    src=Path(__file__).resolve()
    target=src.parent/'supported_review'/src.name
    subprocess.run([sys.executable,'-B',str(target),*args],check=True)

if __name__=='__main__':
    launch(*sys.argv[1:])
