"""Recover endpoint orientation in the archived broad proxy, for sensitivity only.

Read a local ChEMBL 34 archive as text. Compare all records in order to the
private evidence ledger. No reserved outcomes or prediction arrays are used.
"""
import argparse,hashlib,os,time,json,csv
from pathlib import Path
from subprocess import PIPE,Popen
from collections import Counter
import numpy as np

PINS={'reports':'747daf37c580315c6788dc733d359b70d2bc8c3cbc05446cce363e650f49f019',
      'events':'8e1ee065f2f994804ac954970417f194a49c5ebfd5a201132dc803d6610e6d2b',
      'atoms':'1a210abcd06d7f57a93afb06d0338018ef5ac2aa2cf9c6b41a7fc6c1ad956a9e'}

def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def stream(args,name,fields):
    with Popen([args.executable,'--data-only','-t',name,'-f','-',args.archive],stdout=PIPE,bufsize=2**20)as p:
        start=end=False
        count=max(fields)+1
        for line in p.stdout:
            if not start:
                if line.startswith(b'COPY '):
                    cols=line.decode().split('(')[1].split(')')[0].split(', ')
                    assert all(cols[i]==k for i,k in fields.items())
                    start=True
                continue
            if end:continue
            if line.startswith(b'\\.'):end=True;continue
            yield line.rstrip(b'\r\n').split(b'\t',count)
        assert p.wait()==0 and start and end

def run(a):
    t=time.time()
    assert all(sha(getattr(a,k))==v for k,v in PINS.items())
    dump=sha(a.archive)
    with np.load(a.events,allow_pickle=False)as z:e=z['events']
    assert len(e)==3566701
    parents=np.arange(5000000,dtype='i4')
    for j,x,*_ in stream(a,'molecule_hierarchy',{0:'molregno',1:'parent_molregno'}):
        if x.isdigit():parents[int(j)]=int(x)
    idx=np.full_like(parents,-1)
    with np.load(a.reports,allow_pickle=False)as z:idx[z['m']]=np.arange(len(z['m']))
    idx=idx[parents];del parents
    with np.load(a.atoms,allow_pickle=False)as z:heavy=z['ha']
    mask=(idx>=0)&(heavy>0)&(heavy<80)
    assays=set(str(n).encode()for n in np.unique(e['assay']))
    print('ready',len(assays),round(time.time()-t,2),flush=True)
    atlas={};out=np.zeros(len(e),'u2');k=0
    ns={b'nM':10000,b'uM':10,b'mM':.01,b'M':.00001}
    for r in stream(a,'activities',{1:'assay_id',2:'doc_id',4:'molregno',5:'standard_relation',6:'standard_value',7:'standard_units',9:'standard_type'}):
        if r[1]not in assays or not r[4].isdigit() or not mask[int(r[4])]:continue
        if r[6]in (b'',b'\\N'):continue
        try:v=float(r[6])
        except ValueError:continue
        if r[7]in ns:
            if r[5]not in (b'= ',b'=',b'<',b'<=',b'~')or not 0<v<=ns[r[7]]:continue
        elif r[7]==b'%':
            if r[5]not in (b'=',b'>',b'>=',b'~')or v<50:continue
        else:continue
        doc=int(r[2])if r[2].isdigit()else 0
        assert int(r[1])==e['assay'][k] and doc==e['doc'][k] and idx[int(r[4])]==e['drug'][k],k
        pair=(r[7].decode(),r[9].decode())
        out[k]=atlas.setdefault(pair,len(atlas)+1)
        k+=1
        if k%1000000==0:print(k,round(time.time()-t,2),flush=True)
    assert k==len(e)and 0<len(atlas)<65535
    z=np.array([('','')]+list(atlas))
    counts=np.bincount(out)
    assert all(z[j,1]=='Residual Activity' for j in np.unique(out[e['doc']==67108]))
    a.out.mkdir(parents=True,exist_ok=True)
    score=a.out/'types.npz'
    np.savez_compressed(score,id=out,lookup=z)
    with (a.out/'classes.tsv').open('w',encoding='utf-8',newline='')as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['unit','standard_type','rows'])
        for j in np.argsort(-counts):
            if j:w.writerow([*z[j],counts[j]])
    doc=dict(ledger=PINS,dump=dump,code=sha(__file__),n=k,categories=len(atlas),gao=int((e['doc']==67108).sum()),packet=sha(score))
    (a.out/'verified.json').write_text(json.dumps(doc,sort_keys=True,indent=2)+'\n')
    print(doc,round(time.time()-t,2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in [*PINS,'executable','archive','out']:p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
