"""Perform all remaining structural fits by outer screen and audit the comparison."""
import os,sys
from pathlib import Path
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ops'))
    from team22 import dispatch
    geo,name,out=sys.argv[1:]
    sys.argv=[sys.argv[0],'6','6','4','choice/contrast22.py',geo,name,'0','12']
    dispatch()
    from read_spatial22 import evaluate
    evaluate(name,out,geo)
