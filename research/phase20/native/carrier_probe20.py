"""Raw CPU census validation on the predeclared role-zero molecules."""
from pathlib import Path
import argparse,json,os,time
import numpy as np
from carrier20 import c,Carriers,chemistry,need,sha,check,destination,ARCHIVE,BANK
from contract20 import durable

N=4581
PANEL='dfffc137cc3dc75864a0389cf78a7a94abec7a34fcc6a5e639d0fa4f531a5239'
FRAME='b68c8c6ec2b732b24fba4af62a9159c3c781a96f14526304e8caef1c2e6dd0e9'
BASE='cb122727977864c73d78c0812e3a78efac2c945cd05c8ab5121da224b76a750c'
def raw():
    root=c.XX/'inputs/native'
    words=check(root/'carrierA/panel.smi',PANEL).read_text().splitlines()
    with np.load(check(root/'alignA/rows.npz',FRAME),allow_pickle=False)as d:
        rows=d['rows']
    need(len(words)==len(rows)==N and len(np.unique(rows))==N and 15874 not in rows,'Invalid panel')
    return words,rows

def audit(rows):
    p=c.read(c.pin(c.OLDIN/'profiles/late_inputs.npz',c.PROFILES),'q','fp','eligible','fold','address')
    owner=c.read(c.pin(c.LOCAL/'profiles/identity.npz',BASE),'veto','fp','safe','fold','eligible')
    c.eq(p['q'][p['fold']==0],np.sort(rows))
    c.eq(owner['fp'][p['q']],p['fp']);c.eq(owner['fold'][p['q']],p['fold'])
    c.eq(owner['eligible'],p['eligible'])
    need(owner['safe'][p['q']].all() and not owner['veto'][p['address']].any(),'Alias clearance failed')
    return owner['safe'][rows],owner['fp'][rows],p['eligible']

def probe(trial):
    out=destination()
    n=32 if trial else N
    words,rows=raw()
    clear,ref,eligible=audit(rows)
    clear=clear[:n]
    start=time.monotonic()
    fp=chemistry(words[:n])
    c.eq(fp[:,0],ref[:n,0])
    changes=(fp!=ref[:n]).any(2)
    c.log('Raw',len(fp),'differences by view',changes.sum(0),c.sig(fp))
    sc=Carriers(c.THREADS)
    c.eq(sc.eligible,eligible)
    need(np.all(sc.permitted(fp,clear[:n])),'Ineligible input')
    need(not sc.permitted(sc.sc.z[3:8],np.ones(5,bool)).any(),'Known donor accepted')
    need(not sc.permitted(fp[:5],np.zeros(5,bool)).any(),'Unknown identity accepted')
    c.log('Bound',sc.info.stats)
    par=[3,2,4,3,0]
    repeat=sc.scan(fp[par],clear[par],1)
    h=c.note(c.STORE/'curve_A/ranks.json',ARCHIVE)
    need(h['register']==sc.info.stats,'Unexpected carrier counts')
    stamp=dict(pilot=trial,outputs=0,labels=0,trained_models=0,bank=BANK,panel=PANEL,
               archive=ARCHIVE,frame=FRAME,molecules=n,
               view_differences=changes.sum(0).tolist(),fp=c.sig(fp),
               threads=sc.threads,code=sha(__file__),library=sha(Path(__file__).with_name('carrier20.py')))
    if not trial:
        root=Path(os.environ['SCR'])/'native'/os.environ['REL']/os.environ['PBS_JOBID']
        root.mkdir(parents=True,exist_ok=False)
        dst=root/'direct.npy'
        save=np.lib.format.open_memmap(dst,mode='w+',dtype='f2',shape=(n,len(eligible),12,11))
    step=4*c.THREADS
    for k in range(0,len(fp),step):
        sl=slice(k,k+step)
        z=sc.scan(fp[sl],clear[sl])
        if not k:
            c.eq(repeat,z[par]);c.eq(z[:1],sc.scan(fp[:1],clear[:1],1))
            stamp.update(first=c.sig(z[:16]),reversal=c.sig(repeat),singleton=c.sig(z[:1]))
        if not trial:save[sl]=z
        if not k%(step*4):c.log('Scan',k+len(z),time.monotonic()-start)
    if not trial:
        save.flush();del save
        stamp.update(cells=n*len(eligible),array=sha(dst),storage='ephemeral',job=os.environ['PBS_JOBID'],
                     release=os.environ['REL'])
    stamp.update(seconds=time.monotonic()-start)
    durable(out/'summary.json',stamp)
    c.log('PASS',sha(out/'summary.json'),stamp)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    probe(p.parse_args().pilot)

