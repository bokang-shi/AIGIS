"""Collect inference-only arithmetic and sealed original-role registration."""
from pathlib import Path
import ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
FIELDS={'series_service18':('Native','views'),'series_bridge18':('construct',)}
def source():
 body=['''"""Exact C/P23 inference arithmetic. Generated with calendar_extract18.py.

This module instantiates the original-benchmark role in isolation. Its
training cardinality does not alter the chronological service's globals.
"""
from pathlib import Path
import numpy as np
import ctypes as ct
from scipy.special import logsumexp,log_expit
from series_service18 import require,observe,positions,fn
N=481044
''']
 for name,keys in FIELDS.items():
  path=ROOT/(name+'.py')
  raw=path.read_text('utf8')
  nodes={v.name:v for v in ast.parse(raw).body if isinstance(v,(ast.FunctionDef,ast.ClassDef))}
  body.append('# Original numerical module '+name+' '+hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
  for label in keys:
   text=ast.get_source_segment(raw,nodes[label])
   assert text and len(text)>50
   body.append(text+'\n')
 return ''.join(body)
def verified(write=False):
 text=source()
 target=ROOT/'calendar_numeric18.py'
 compile(text,str(target),'exec')
 if write:target.write_text(text,'utf8',newline='\n')
 assert target.read_text('utf8')==text
 return hashlib.sha256(target.read_bytes()).hexdigest()
if __name__=='__main__':print(verified('--write'in sys.argv))

