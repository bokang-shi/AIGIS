"""Endpoint-rank calibration on the full receptor list.

The independent transforms use only one compound's scores across all 2,607
receptors. The optional receptor quantiles use other unlabeled molecules and
must be reported as retrospective cohort-level normalization. They are not
single-molecule routes. No response mask is an input of any transform.
"""
from pathlib import Path
import os,sys,time,json,hashlib
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from slice22 import ROOT,HERE,CELLS,sha
from strong_read22 import read

SEED=[83117,21109,19993,75521]
ARMS=['ordinal','ordinalD','ordinalR','ordinalN','inverse','turnover','turnoverR','turnoverN','omit','clone','rotate','decoy']

def z(y,axis):
    return (y-y.mean(axis,keepdims=True))/y.std(axis,keepdims=True).clip(1.e-7)

def transforms(y):
    assert y.shape==(573,2607,3) and np.isfinite(y).all()
    q=(rankdata(y,axis=1,method='average')-.5)/y.shape[1]
    qr=(rankdata(y,axis=0,method='average')-.5)/y.shape[0]
    v=ndtri(q);w=ndtri(qr)
    yy=z(y,1)
    raw=z(y,(0,1))
    lo=np.minimum(np.mean(v,axis=2),np.median(v,axis=2))
    result={
        'avg':raw.mean(2),'percent':q.mean(2),'std':yy.mean(2),
        'normal':v.mean(2),'worst':lo,'median':np.median(q,axis=2),
        'agreement':v.mean(2)-.35*v.std(2),'best':v.max(2),
        'ranked':np.log(1./(1.004-q)).mean(2),'meanKi':v[:,:,0],'meanKd':v[:,:,1],
        'meanIC50':v[:,:,2],'low':np.quantile(v,.2,axis=2),
        'conditional':.65*v.mean(2)+.35*raw.mean(2),
        'cohortRank':qr.mean(2),'cohortStd':w.mean(2),
        'cohortReceptor':z(y,0).mean(2),'cohortBoth':.55*v.mean(2)+.45*w.mean(2),
        'cohortDemean':z(yy,0).mean(2),
    }
    return result
def digest(x):return hashlib.sha256(np.ascontiguousarray(x,'<f8').tobytes()).hexdigest()
def component(arm):
    ep=20 if arm in ('omit','clone','rotate','decoy')else 32
    codes={};v=None
    for seed in SEED:
        _,_,x,meta=read(('strongA',arm,seed,ep))
        codes[f'{arm}_{seed}']=meta
        if v is None:v=x[:,:,:3,:].astype('d')
        else:v+=x[:,:,:3,:]
    v/=len(SEED)
    return v,codes

def run():
    t=time.monotonic();proof={};packet={};draws={}
    d=ROOT/'results/response'/os.environ['UNIT']
    d.mkdir(exist_ok=True,parents=True)
    assert sha(HERE/'strong22.py')=='89b74ab1d8d2c2e9cd646d86d14ab75a2acf82abfecdf53c83978c57dc335db9'
    inputs={}
    with ThreadPoolExecutor(max_workers=min(6,int(os.environ['THREADS'])))as pool:
        for arm,(v,source)in zip(ARMS,pool.map(component,ARMS)):
            inputs[arm]=v;proof.update(source)
            print('LOADED',arm,time.monotonic()-t,flush=True)
    inputs['average']=np.mean(list(inputs.values()),axis=0)
    inputs['no_extra']=np.mean([inputs[k]for k in ('ordinalN','turnoverN','omit')],axis=0)
    inputs['protein']=np.mean([inputs[k]for k in ('ordinal','turnover','clone')],axis=0)
    inputs['reassigned']=np.mean([inputs[k]for k in ('ordinalR','turnoverR','rotate')],axis=0)
    def apply(key):
        v=inputs[key]
        for i,n in enumerate(['Margin','Mean']):
            menu=transforms(v[:,:,:,i])
            if key in ('average','inverse','no_extra','protein','reassigned'):
                selected=list(menu)
            else:
                selected=['percent','normal','std','avg','cohortBoth']
            for method in selected:
                name=key+n+'_'+method
                x=menu[method]
                assert np.isfinite(x).all()
                packet[name]=digest(x)
                draws[name]=x
        print('PREDICTED',key,time.monotonic()-t,flush=True)
    with ThreadPoolExecutor(max_workers=min(6,int(os.environ['THREADS'])))as pool:
        list(pool.map(apply,inputs.keys()))
    rec=dict(source=sha(Path(__file__)),reader=sha(HERE/'strong_read22.py'),inputs=proof,posterior=packet,measurement_mask=False,
         held_labels=False,shape=[573,2607],study=ARMS,seed=SEED,epoch=[20,32])
    release=d/'forecasts.json'
    release.write_text(json.dumps(rec,sort_keys=True,indent=1)+'\n')
    print('SEALED',len(draws),sha(release),flush=True)
    assert sha(HERE/'grade_cells.npz')==CELLS
    with np.load(HERE/'grade_cells.npz')as z:ix=z['i'],z['j']
    bank={k:draws[k][ix]for k in sorted(draws)}
    np.savez_compressed(d/'issued.npz',**bank)
    meta=dict(source=rec['source'],sha=sha(d/'issued.npz'),index=CELLS,forecasts=sha(release),job=os.environ['PBS_JOBID'])
    (d/'issued.json').write_text(json.dumps(meta,sort_keys=True,indent=1)+'\n')
    print('ISSUED',len(bank),sha(d/'issued.json'),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
