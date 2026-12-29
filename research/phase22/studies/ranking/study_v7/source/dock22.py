"""Attach a small number of frozen, challenge-eligible historical scorers.

The full compact union was assembled for storage efficiency. Only caller
proposals are gathered. No extra identities from that union are returned
as candidates. Candidate source policies stay separate across modes.
"""
from vault import *
from analogues22 import baseline
from fusion_read22 import inputs
from molecular_read22 import graph
from scipy.special import expit,log_expit
from types import SimpleNamespace as NS
MARGIN='1461f5d53af446e10e3164aedd9c92d973111b75cf5a6a30963df820e77edbc1'
def align(probes,ids,valid=True):
    assert len(probes)==len(ids)
    a=np.full((len(ids),P+1),-1,'i2')
    q=np.arange(len(a))[:,None]
    a[q,probes]=np.arange(probes.shape[1])
    a[:,P]=-1
    location=a[q,ids]
    if valid:
        assert (location>=0).all()
        eq(probes[q,location],ids)
    return location
def margin(q,ids):
    z=read(check(OUT/'controls/margin.npz',MARGIN))
    pos=align(z.pop('ids')[q],ids,False);r=q[:,None]
    real=pos>=0
    return NS(available=real,**{k:v[r,pos.clip(min=0)].astype('f')for k,v in z.items()if v.ndim>=2 and v.shape[1]==72})
def attach(q,ids,names):
    z,m=inputs();eq(z['q'],q)
    pos=align(z['ids'],ids)
    i=np.arange(len(ids))[:,None]
    root=ARCHIVE/'fusion1'
    fields={};notes={}
    for name in names:
        if name.startswith('graph_'):
            _,model,epoch=name.split('__')
            model=graph(model,int(epoch));eq(model.q,q);eq(model.window,z['ids'])
            x=model.controls[i,pos]
            notes[name]=model.stamp
        else:
            note=m['files'][name]
            u=read(check(root/(name+'.npz'),note['sha']))['x']
            a,b=[np.asarray(note[k],'f')for k in ('lower','upper')]
            x=np.moveaxis(u[:,i,pos],0,-1).astype('f')*((b-a)/255.)+a
            notes[name]=note['sha']
        assert x.shape[:2]==ids.shape and np.isfinite(x).all()
        fields[name]=x
    return fields,notes
def convert(value,mpnn=False):
    a,b,l,o=np.moveaxis(value,2,0)
    if mpnn:a,b=b,a
    active=log_expit(a);report=log_expit(b);signed=log_expit(l)
    utility=np.logaddexp(active,report+signed)-np.log(2.)
    return NS(active=active,report=report,utility=utility,signed=signed,raw=a,exposure=b,activity=l,other=o)
def relative(x):return x-x[:,:1]
def get_rank(ids,other):
    return np.where(ids[:,:,None]==other[:,None],np.arange(1,other.shape[1]+1),other.shape[1]+1).min(2)
def support(ids,others,tied):
    yes=np.zeros_like(ids,'f')
    leader=np.zeros_like(ids,'f')
    for k in range(tied.shape[1]):
        r=get_rank(ids,others[tied[:,k]])
        yes+=r<=10
        leader+=r==1
    return yes/tied.shape[1],leader/tied.shape[1]
def promote(orders,member,lift,allow=None):
    # Move a chosen competitor to first place. Existing intervening targets
    # move down by one, retaining relative order; a novel entry costs slot 10.
    ok=lift if allow is None else lift&allow
    matched=orders==member[:,None]
    j=np.where(matched,np.arange(K),K).min(1)
    dest=np.broadcast_to(np.arange(K),orders.shape).copy()
    dest-=ok[:,None]&(dest<=j[:,None])&(dest>0)
    out=take(orders,dest)
    out[ok,0]=member[ok]
    return out
