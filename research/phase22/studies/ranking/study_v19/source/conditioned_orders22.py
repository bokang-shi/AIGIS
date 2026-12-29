"""Forecast conditional activity changes on an already signed v14 list.

The training readers never receive this list. Scoring takes only each
query's current ten receptor addresses. No assay signs or measurement
addresses participate. Both modes preserve the first position and all ten
original members, and only Joint Prediction reads the Joint lists.
"""
from vault import *
from scipy.special import expit,log_expit
from types import SimpleNamespace as NS
from conditioned_fit22 import bind,Conditioned,CASES
import extended_replay22 as reader
import argparse

BASE=OUT/'retrospective'
BOX=BASE/'conditioned'
TIMING='d303099cf8bd10b7f17cad2c4336629574b62ab5723b293dfb5a9ec32fd2bda9'
def baseline():
    header=BASE/'menus/orders_v14.json'
    meta=file(check(header,TIMING));assert not meta['labels']and meta['roles']==['ind','joint']
    d=read(check(header.with_suffix('.npz'),meta['packet']),'target','q','axis','fold')
    for k,v in d.items():assert sig(v)==meta['fields'][k]
    q=d['q'];eq(q,np.delete(np.arange(N),15874))
    axis=d['axis'];assert len(axis)==S
    index=np.searchsorted(axis,d['target'])
    eq(axis[index],d['target'])
    return NS(**d,index=index)
def action(x,ids):
    assert x.shape==(len(ids),10,8)
    report,active,sign,report2,active2,sign2,px,other=np.moveaxis(x,2,0)
    cp=sign+.40*px
    probability=.74*expit(cp)+.26*expit(sign2)
    credibility=.46*expit(report)+.54*expit(report2)
    odds=.74*cp+.26*sign2
    exposure=np.log(.08+credibility)
    strength=odds+.29*exposure
    position=np.arange(10)
    idx=np.arange(len(ids))[:,None]
    policies={}
    # A candidate judged weak must lose to a candidate with opposite
    # signed evidence. Directly moving one candidate leaves rank one and
    # the relative positions of the other eight candidates untouched.
    for threshold,weight,name in [(.31,.14,'margin'),(.21,.28,'strict')]:
        old=1+np.argmin(strength[:,1:3]+weight*(3-position[1:3]),axis=1)
        new=3+np.argmax(strength[:,3:7]-weight*(position[3:7]-3),axis=1)
        v=np.arange(len(ids))
        go=(probability[v,old]<threshold)&(probability[v,new]>1.-threshold)
        go&=(strength[v,new]-strength[v,old])>(1.5+weight*(new-old))
        revised=ids.copy()
        r=v[go];i=old[go];j=new[go]
        revised[r,i]=ids[r,j];revised[r,j]=ids[r,i]
        policies[name]=revised
    # A continuous concentration-adjusted preference over the existing
    # order. A reciprocal positional cost prevents wholesale replacement.
    for label,start,charge in [('tail',3,.78),('all',1,.96)]:
        utility=probability+.09*credibility-charge*np.log1p(position)
        pick=np.argsort(-utility[:,start:],axis=1,kind='stable')+start
        order=np.column_stack([ids[:,:start],ids[idx,pick]])
        policies[label]=order
    for altered in policies.values():
        eq(altered[:,0],ids[:,0]);eq(np.sort(altered,axis=1),np.sort(ids,axis=1))
    return policies
@reader.torch.inference_mode()
def generate(name,m,d):
    p=BOX/(name+'.json')
    if p.exists():raise FileExistsError(name)
    load=bind(reader.load,Report=Conditioned)if name in CASES else reader.load
    network,targets,card=load(name,m,d)
    values=np.zeros((*d.target.shape,8),'f')
    for j in range(0,len(d.q),352):
        section=slice(j,j+352)
        query=d.q[section]
        batch=m.block(query,False);assert batch.ask is None
        field=network.project(network.chemistry(batch),targets).numpy()
        values[section]=field[np.arange(len(query))[:,None,None],d.index[section]]
    assert np.isfinite(values).all()
    outputs={}
    for k,label in enumerate(('ind','joint')):
        for tag,v in action(values[:,k],d.target[:,k]).items():
            outputs[label+'__'+tag]=v
    path=p.with_suffix('.npz');npz(path,records=values,**outputs)
    note=dict(input=TIMING,trained=sha(card),architecture=name,stored=sha(path),measured=False,
         apparatus=sha(Path(__file__)),reader=sha(reader.HERE/'extended_replay22.py'),
         issue={k:sig(v)for k,v in outputs.items()},values=sig(values),roles=sig(d.q))
    report(p,note)
    log('emitted',name,sha(p),[int((d.target[:,int(k.startswith('joint'))]!=v).any(1).sum())for k,v in outputs.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',nargs='+',choices=[*CASES,'common','conditional','paired'])
    args=p.parse_args()
    reader.torch.set_num_threads(4);reader.torch.set_float32_matmul_precision('highest')
    d=baseline();m=reader.take_queries(d)
    for name in args.models:generate(name,m,d)
