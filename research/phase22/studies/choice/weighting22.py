"""Expose how changing the six-screen weighting changes the question."""
import json
from pathlib import Path
import numpy as np
import os,sys
from six19 import load,sha,source_controls,totals
from review19 import table,KEYS

def compute(root,output):
    d=load()
    p=root/'predictions.npz'
    assert sha(p)==json.loads((root/'signed.json').read_bytes())[p.name]
    rows=[]
    with np.load(p,allow_pickle=False)as a:
        for k,v in {**source_controls(d),**{n:a[n]for n in a.files}}.items():
            for metric,field,value in zip(KEYS,totals(d,v,True),totals(d,v)):
                arm=d.doc[d.i]if metric=='choice'else d.doc[d.a]
                raw=np.mean(field,dtype='d')
                balanced=np.mean([field[arm==a].mean(dtype='d')for a in range(1,7)])
                rows.append(dict(method=k,metric=metric,n=len(field),
                                 registered=float(value),row_mean=raw,arm_mean_of_raw=balanced))
    table(output,rows)

if __name__=='__main__':
    compute(Path(os.environ['XXII'])/'results/choice/nested_a',Path(sys.argv[1]))
