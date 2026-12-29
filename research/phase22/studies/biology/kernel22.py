"""Restore the Original protein axis. Project reviewed features by exact sequence."""
import os,time,json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigvalsh
from threadpoolctl import threadpool_limits
from cohort22 import sys,BASE,FAST,T,PLAN,THREADS,note,sha,log,save,load,package
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
PINS={
  'axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad',
  'pfam.npz':'b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd',
  'pfam_meta.npz':'c5e7947075c27ec5b8cfcff4b952ed879d2445f4af6f535ae871bd944ab4b193',
  'esm.npy':'47db9ba7b56444138754f18e8b6c28e0da475e8bd240b04778aaf0a15bb4211d',
  'esm_domain.npy':'ef2e27e2ccd94dad9d65d0e4a6c5cc9703de26b0e4ebfdaa4895c885eb19b97a',
  'esm_cavity.npy':'6a086c9c71ddf0c1454a2b02825528c7b6ee6292e098a690c56c4e31037383d7',
  'esm_cavity_control.npy':'184e78fc7e9cae96279bcfb7c6bc720f81b7d2c7f224ad9eda98d3b77b4ba23e'}
RAW=Path(os.environ['XVIII'])/'inputs/registry/full'
def file(name):
    path=RAW/name
    assert sha(path)==PINS[name]
    return path
def norm(x):
    ok=np.isfinite(x).all(1)&(np.abs(x).sum(1)>0)
    y=np.where(ok[:,None],x,0.).astype('d')
    return y/np.linalg.norm(y,axis=1,keepdims=True).clip(1.e-10),ok
def normalized(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-10)
def cosine_rep(z,where,full):
    # Average only finite nonpadding regional descriptors. Retain
    # the three independent depth channels for the full sequence.
    y=z[where].astype('f8')
    ok=np.isfinite(y).all(2)&(np.abs(y).sum(2)>0)&(where>=0)[:,None]
    y[~ok]=0.
    totals=ok.sum(1)
    if full:
        assert y.shape==(T,3,1280)
        use=ok.all(1)
        y[use]-=y[use].mean(0)
        y[~use]=0.
        v=np.column_stack([normalized(y[:,i])*np.sqrt(w) for i,w in enumerate([.25,.25,.5])])
    else:
        use=totals>0
        y=y.sum(1)/totals[:,None].clip(1)
        y[use]-=y[use].mean(0)
        v=normalized(y)
    return v@v.T,use
def reviewed(axis):
    a=load(RAW/'axis.npz',PINS['axis.npz'])
    assert str(a['axis_sha256'])==AXIS
    r=a['legacy_to_row'][axis].astype('i8')
    use=(r>=0)&(a['acc'][r]==a['legacy_acc'][axis])&(a['seq_sha256'][r]==a['legacy_seq_sha256'][axis])
    r[~use]=-1
    assert use.sum()>=2050
    log('MAPPED',int(use.sum()),len(np.unique(r[use])))
    proof=load(RAW/'pfam_meta.npz',PINS['pfam_meta.npz'],['axis_sha256','acc'])
    np.testing.assert_array_equal(proof['acc'],a['acc'])
    assert str(proof['axis_sha256'])==AXIS
    mx=sp.load_npz(file('pfam.npz')).tocsr()[r].astype('d')
    mx=sp.diags(use.astype('d'))@mx
    mx.eliminate_zeros()
    assert not mx.tocsr()[~use].nnz
    mx.data.fill(1.)
    freq=mx.sum(0).A1
    mx=mx@sp.diags(np.sqrt(np.log1p(len(axis)/(freq+1.))))
    size=np.sqrt(mx.multiply(mx).sum(1).A1)
    mx=sp.diags(1/size.clip(1.e-9))@mx
    graphs={'pfam':(mx@mx.T).toarray()}
    masks={'exact':use,'pfam':size>0}
    for key,name in [('whole','esm.npy'),('domain','esm_domain.npy'),('cavity','esm_cavity.npy'),
                     ('placebo','esm_cavity_control.npy')]:
        z=np.load(file(name),mmap_mode='r',allow_pickle=False)
        assert z.shape[0]==20429 and z.shape[-1]==1280
        if z.ndim==2:z=z[:,None]
        graphs[key],masks[key]=cosine_rep(z,r,key=='whole')
        log('REGION',key,z.shape,int(masks[key].sum()))
    # Compare cavity and control only on receptors with both kinds of
    # usable annotation. The remainder keeps the same diagonal.
    common=masks['cavity']&masks['placebo']
    for k in ('cavity','placebo'):
        graphs[k][~common]=0.;graphs[k][:,~common]=0.
    masks['both_regions']=common
    return graphs,masks

def main(name):
    p=package()
    dest=BASE/name;work=FAST/name
    for d in (dest,work):d.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').is_file()
    h,_=p.f.wb.f.profiles()
    axis=h['eligible'].astype('i8')
    assert len(axis)==T and np.all(np.diff(axis)>0)
    prev,report=p.w.kernels(h)
    bank=dict(zip(p.w.ARMS,prev))
    legacy=load(Path(os.environ['BIO'])/'inputs/biology.npz',p.w.BIOLOGY)
    masks={}
    for k in ('seq','esm','family','mf','pathway','physical'):
        sub=legacy[k][np.ix_(axis,axis)].astype('d')
        assert np.isfinite(sub).all()
        bank[k]=.5*(sub+sub.T)
        masks[k]=np.abs(sub).sum(1)>0
    s=legacy['static'][axis].astype('d')
    assert s.shape==(T,39) and np.isfinite(s).all()
    y=(s-s.mean(0))/s.std(0).clip(1.e-7)
    y=normalized(y.clip(-5,5))
    bank['metadata']=y@y.T
    new,mask=reviewed(axis)
    masks.update(mask);bank.update(new)
    def condition(key):
        gram=bank[key]
        np.fill_diagonal(gram,1.)
        np.testing.assert_allclose(gram,gram.T,atol=1.e-9)
        val=float(eigvalsh(gram,subset_by_index=[0,0])[0])
        gap=max(0.,.00001-val)
        if gap>0:
            gram/=1+gap
            np.fill_diagonal(gram,1.)
        report[key]=dict(minimum=val,correction=gap,hash=p.c.sig(gram))
    for k in list(bank):
        if k not in p.w.ARMS:condition(k)
    for name2,parts in {
          'structure':dict(whole=.28,pfam=.20,domain=.26,cavity=.26),
          'structure_control':dict(whole=.28,pfam=.20,domain=.26,placebo=.26),
          'functional':dict(family=.22,mf=.31,pathway=.20,physical=.27),
          'full':dict(biology=.42,whole=.14,pfam=.08,domain=.10,cavity=.12,physical=.08,metadata=.06),
          'full_control':dict(biology=.42,whole=.14,pfam=.08,domain=.10,placebo=.12,physical=.08,metadata=.06),
          'augmented':dict(full=.55,panel=.45)
        }.items():
        assert abs(sum(parts.values())-1)<1.e-7
        bank[name2]=sum(share*bank[key]for key,share in parts.items())
        report[name2]=dict(parts=parts,hash=p.c.sig(bank[name2]))
    masks.update(axis=axis,placement=h['placement'],alternate=h['alternative'])
    assert np.array_equal(bank['biology'][np.ix_(h['placement'],h['placement'])],bank['matched'])
    files={}
    for k,g in bank.items():
        assert g.shape==(T,T) and np.isfinite(g).all()
        f=work/(k+'.npy')
        with f.open('wb')as stream:np.save(stream,g)
        files[k]=sha(f)
    receipt=save(dest/'axis.npz',**masks)
    stamp=p.c.save(dest/'verified.json',dict(code=sha(__file__),plan=sha(PLAN),axis=receipt,legacy=p.w.BIOLOGY,
                registry=PINS,keys=list(bank),matrices=files,diagnostics=report,labels=False,
                observed={k:int(v.sum())for k,v in masks.items()if v.dtype==bool}))
    log('SEALED',stamp,receipt,len(bank))
if __name__=='__main__':
    with threadpool_limits(min(THREADS,8)):main(sys.argv[1])
