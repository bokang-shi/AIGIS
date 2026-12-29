"""Read descriptions of the previously authorised D history assays only."""
import sys,os,time,re,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import response_source19 as a
from paired_dose22 import data,sha,write,ROOT,BLOCK,CARD,say
FOLDER=ROOT/'results/response/assayAudit'
def read():
    d=data()
    keys=np.unique(d['assay'][d['dose']==-1])
    assert len(keys)==24288
    for f in [a.PG,a.DMP]:
        assert sha(f)==a.FILES[f]
    wanted=set(str(int(s)).encode()for s in keys)
    s={}
    for record in a.stream('assays',{0:'assay_id',2:'description',12:'tid'}):
        if record[0] not in wanted:continue
        k=int(record[0])
        assert k not in s
        s[k]=record[2].decode('utf8',errors='replace')
    assert set(s)==set(keys)
    FOLDER.mkdir(exist_ok=True,parents=True)
    file=FOLDER/'description.json'
    write(file,s)
    say('DESCRIPTIONS',len(s),sha(file))
    expr=re.compile(r'\d+(?:\.\d+)?\s*(?:pM|nM|uM|µM|μM|mM)\b')
    base=Counter(len(expr.findall(t))for t in s.values())
    say('MATCHES',base.most_common(10))
    before=Counter(t[max(0,m.start()-5):m.start()].lower() for t in s.values()for m in expr.finditer(t))
    after=Counter(t[m.end():m.end()+7].lower() for t in s.values()for m in expr.finditer(t))
    say('PREFIX',before.most_common(13));say('SUFFIX',after.most_common(19))
if __name__=='__main__':read()
