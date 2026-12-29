"""Materialize every current winner and challenger under the archived sign heads.

Every example has the same ten nominations irrespective of measurement
availability. Evaluation-only measured addresses are explicitly absent.
"""
from prior_full22 import H,ORD,IDS,INPUT
from preference_rank22 import packets,release,gather,response,pair_source,promote
from extended_pairs22 import *
from scipy.special import expit,log_expit
from types import SimpleNamespace as NS
import argparse
PLACE=OUT/'retrospective/menus'
def issued():
    p=PLACE/'lists.json'
    spec=file(p)
    check(HERE/'prior_slate22.py',spec['script'])
    check(HERE/'extended_offer22.py',spec['release'])
    assert spec['request']==INPUT and spec['targets']==IDS
    d=read(check(p.with_suffix('.npz'),INPUT))
    q=d['q'];axis=d['axis']
    eq(q,np.flatnonzero(roster()['safe']));eq(axis,roster()['eligible']);eq(d['fold'],roster()['fold'][q])
    base=packets(q)
    for i,k in enumerate(('ind','joint')):
        eq(base[k][q],d['target'][:,i])
        assert sig(base[k])==spec['parent'][k]
    assert sig(d['target'])==IDS
    f=ARCHIVE/'menus/menus.json'
    receipt=file(f)
    assert receipt['control']==ORD and receipt['prior']==H
    assert receipt['requests']==INPUT and receipt['order']==IDS
    check(HERE/'prior_full22.py',receipt['source'])
    raw=read(check(f.with_suffix('.npz'),receipt['packet']))
    assert raw['heads'].tolist()==receipt['heads']
    assert sig(raw['values'])==receipt['predictions']and np.isfinite(raw['values']).all()
    return NS(q=q,axis=axis,base=base,prior=raw['values'],heads=raw['heads'].tolist(),source=sha(p),historical=sha(f))
def heads(m,i):
    values=m.prior[:,i].astype('f')
    return NS(**{key:a for key,a in zip(m.heads,values.transpose(2,0,1))})
def expanded(m,graph):
    from extended_replay22 import take_queries,load as materialize,torch
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    with torch.inference_mode():
        t=take_queries(m)
        net,bank,f=materialize('common',t,m)
        assert sha(f)==graph.receipt
        expected=np.stack([m.base[k][m.q]for k in ['ind','joint']],1)
        ix=np.searchsorted(m.axis,expected);eq(m.axis[ix],expected)
        out=np.zeros((*expected.shape,8),'f')
        for i in range(0,len(m.q),352):
            sl=slice(i,i+352)
            b=t.block(m.q[sl],False);assert b.ask is None
            pred=net.project(net.chemistry(b),bank).numpy()
            out[sl]=pred[np.arange(len(b.metadata))[:,None,None],ix[sl]]
    assert np.isfinite(out).all()
    graph.full=out
    log('recomputed',out.shape)
def attach(m,graph,resp,prior,i):
    name=('ind','joint')[i];old=m.base[name][m.q]
    old_values,valid=gather(graph,old)
    raw=graph.full[:,i]
    dif=np.abs(old_values[valid]-raw[valid])
    assert dif.max()<1. and dif.mean()<.1
    log(name,'gaps',int((~valid).sum()),'mean_abs',float(dif.mean()))
    records={};records['common']=raw[:,:,2]
    records['response']=pair_source(resp,m.q,old)[:,:,0]
    x=heads(m,i)
    for k,v in vars(x).items():records[k]=v
    for tag,bank in [('cp',prior.cp),('w',prior.w)]:
        aa,aw,wa,ww=cell(bank,old,old[:,:1])
        records[tag+'_g']=aw
        records[tag+'_l']=wa
        records[tag+'_aa']=aa
        records[tag+'_ww']=ww
    return NS(order=old,arm=name,raw=raw,**records)
def make(tag):
    m=issued()
    net=release('common');res=response();c=ledger();eq(net.q,m.q)
    expanded(m,net)
    details={}
    for i in [0,1]:
        x=attach(m,net,res,c,i)
        p=PLACE/tag/(x.arm+'.npz')
        values={k:v for k,v in vars(x).items()if k!='arm'}
        for v in values.values():assert v.shape[:2]==(len(m.q),10)and np.isfinite(v).all()
        npz(p,**values,q=m.q)
        details[x.arm]=dict(file=sha(p),entries={k:sig(v)for k,v in values.items()})
    report(PLACE/tag/'receipt.json',dict(script=sha(Path(__file__)),graph=net.receipt,response=res.receipt,history=c.digest,
          requests=m.source,raw=m.historical,slates=details,replay=sha(HERE/'extended_replay22.py')))
def load(tag):
    p=PLACE/tag/'receipt.json';z=file(p)
    check(HERE/'history_menu22.py',z['script'])
    assert check(ARCHIVE/'menus/menus.json',z['raw'])
    assert check(PLACE/'lists.json',z['requests'])
    samples={}
    q=np.flatnonzero(roster()['safe'])
    for name,res in z['slates'].items():
        d=read(check(p.parent/(name+'.npz'),res['file']))
        eq(d.pop('q'),q)
        for k,v in d.items():assert sig(v)==res['entries'][k]
        samples[name]=NS(**d,arm=name)
    return NS(prepared=samples,q=q,digest=sha(p))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tag')
    make(a.parse_args().tag)
