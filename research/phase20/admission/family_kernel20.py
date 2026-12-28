"""Protein evidence without historical experiments, activity labels or identities as features."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy import sparse
import os,sys
import admit20 as c
import family_scope20 as cohort

REG='9935271ada8fa744a84eb5736aadf83f8128ff30e70248a99fbe50082ed60990'
FILES=cohort.FILES+('family_kernel20.py','FAMILY_KERNEL.md')
RELATIONS=('sequence','biological','cavity','random_region')
ROOT=cohort.ROOT/'kernel'
PINS={
 'esm.npy':'47db9ba7b56444138754f18e8b6c28e0da475e8bd240b04778aaf0a15bb4211d',
 'esm_cavity.npy':'6a086c9c71ddf0c1454a2b02825528c7b6ee6292e098a690c56c4e31037383d7',
 'esm_cavity_control.npy':'184e78fc7e9cae96279bcfb7c6bc720f81b7d2c7f224ad9eda98d3b77b4ba23e',
 'esm_cavity.npz':'e322743c02efedd70425eac07c130521e99bdc23b5a414e2a3887237281443dc'}
def records():
    h=c.note(cohort.ROOT/'eligibility.json',REG)
    if h['source']!=c.code(cohort.FILES)or h['signs']or h['assessment']:
        raise ValueError('held registration changed')
    data=c.read(c.pin(cohort.ROOT/'eligibility.npz',h['record']))
    assert h['fields']=={a:c.sig(z)for a,z in data.items()}
    return h,data
def file(name):
    return c.pin(Path(os.environ['XVIII'])/'inputs/registry/full'/name,PINS[name])
def relation(z,ok):
    x=z.astype('f')
    assert x.ndim==2 and len(x)==len(ok)and ok.any()
    x[ok]-=x[ok].mean(0,dtype='d').astype('f')
    x[~ok]=0.
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-7)
    k=x@x.T
    k=.5*(k+k*k)
    return (k+k.T)*.5
def terms(rows):
    z=NS(**c.read(cohort.file('annotation23.npz'),'axis_sha256','row','col','group_names',
                'groups','covered','sequence_changed'))
    assert str(z.axis_sha256)==cohort.AXIS
    a=sparse.csr_matrix((np.ones(len(z.row),'f4'),(z.row,z.col)),
                  shape=(cohort.N,len(z.groups)))[rows]
    usable=z.covered[rows]&~z.sequence_changed[rows]
    a=a.multiply(usable[:,None]).tocsr()
    a.eliminate_zeros()
    out=np.zeros((len(rows),len(rows)),'f')
    for weight,groups in ((.5,('go_F','ec3','ec4')),(.5,('go_P','go_C','Reactome'))):
        cols=np.flatnonzero(np.isin(z.group_names[z.groups],groups))
        if len(cols)<50:raise ValueError('functional archive unavailable')
        x=a[:,cols].tocsr()
        x.data.fill(1)
        count=np.bincount(x.indices,minlength=x.shape[1])
        x.data*=np.sqrt(np.log((1.+len(rows))/(1.+count[x.indices]))+.2)
        k=(x@x.T).toarray()
        d=np.sqrt(np.diag(k)).clip(min=1.e-7)
        out+=weight*k/(d[:,None]*d[None,:])
    return out
def context(x,row):
    masks=x['exact'];n=len(row)
    query=lambda name:np.load(file(name),mmap_mode='r')[row].astype('f')
    raw=query('esm.npy');genuine=query('esm_cavity.npy');other=query('esm_cavity_control.npy')
    meta=c.read(file('esm_cavity.npz'),'mask','count','control_positions','control_overlap','axis_sha256')
    assert str(meta['axis_sha256'])==cohort.AXIS and raw.shape==(n,3,1280)
    mask=meta['mask'][row]
    c.eq(mask,np.any(genuine!=0,axis=2));c.eq(mask,np.any(other!=0,axis=2))
    c.eq(meta['count'][row],np.sum(meta['control_positions'][row]>=0,axis=2))
    assert (meta['control_overlap'][row]<=meta['count'][row]).all()
    valid=mask.any(1)
    global_term=sum(relation(raw[:,k],np.ones(n,bool))for k in range(3))/3.
    archive=terms(row)
    blend=.65*global_term+.35*archive
    def local(z):
        # Compare deviations from the global mean of the same ESM layer.
        centroid=((z-raw[:,2:3,:])*mask[:,:,None]).sum(1)/np.maximum(1,mask.sum(1,keepdims=True))
        return .75*blend+.25*relation(centroid,valid)
    fields=[global_term,blend,local(genuine),local(other)]
    matrix=np.zeros((len(fields),c.S,c.S),'f')
    for j,a in enumerate(fields):
        matrix[j][np.ix_(masks,masks)]=a
        np.testing.assert_allclose(a,a.T,atol=2.e-6)
        assert np.isfinite(a).all()
    flags=np.zeros((c.S,2),'i1')
    flags[masks,0]=np.diag(archive)>0
    flags[masks,1]=valid
    details=dict(exact=n,annotated=int(flags[:,0].sum()),regions=int(valid.sum()),
        represented=int(mask.sum()),selected=int(meta['count'][row].sum()),
        overlap=int(meta['control_overlap'][row].sum()))
    return matrix,flags,details
def run():
    _,x=records()
    rows=x['row'][x['exact']]
    matrix,flags,detail=context(x,rows)
    values=dict(axis=x['target'],matrix=matrix,covered=flags)
    key=c.store(ROOT/'evidence.npz',values,False)
    seal=c.save(ROOT/'evidence.json',dict(source=c.code(FILES),inputs=PINS,folds=REG,
          data=key,names=list(RELATIONS),signs=False,assessment=False,statistics=detail,
          shape=list(matrix.shape),terms={k:c.sig(v)for k,v in values.items()}))
    c.log('PROTEIN CONTEXT',seal,detail)
    return seal
if __name__=='__main__':
    with c.threadpool_limits(limits=c.THREADS,user_api='blas'):run()
