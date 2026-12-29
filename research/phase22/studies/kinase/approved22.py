"""Shared approved dev-only inputs for the six kinase studies, 947 x 424."""
from pathlib import Path
from types import SimpleNamespace as Box
import os,sys,json,time
import numpy as np
import screen19 as b
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import HOME,THREADS,log,load,save,signed,note,sha,provenance

KIN=Path(os.environ['XX'])
INPUT=KIN/('src' if (KIN/'src/nested20.npz').exists() else 'kinase')
OUTPUT=HOME/'results/kinase'
MODEL=HOME/'models/kinase'
SCREEN=b.CODE
NESTED='c928b53e51172967fad94f96db68e9dddd34c7487b9f3b051657f00f812635d5'
DOSE='3fddee727dbcd166a1f1e59d887f025d61f491c34dab577858c9aafe156da364'
ORIGIN='1562cd4e555e9cf4b10ff3afa5d6bd41ba7ab0f90b134f36f1bc70ec2d6d3374'
RECEPTOR='b2ed4e5bf7f2836c1add7421b61bfd17d4f3915a4ea894dccc49f7dead4a8cd7'
HIST=('prior_mix','prior_chemical_expert','prior_boost','prior_committee',
      'historic_all_s','historic_all_tested','historic_all_c','historic_all_dose',
      'historic_fold_adjust','historic_free_s','historic_fold_contrast','historic_fold_pot',
      'historic_aff_s','historic_inh_s','historic_aff_c','historic_inh_c')
REGION=('residues','family','modern_esm','modern_esm_domain','modern_esm_sites','modern_esm_cavity',
        'modern_esm_sites_control','modern_esm_cavity_control','relation_pocket','relation_profile')
VIEWS=['gram_r2','gram_features','gram_circular','gram_response','gram_neural']
def standard(x,eps=.03,cap=6.,axis=1):
    v=x.astype('f')
    return np.clip((v-v.mean(axis,keepdims=True))/(v.std(axis,keepdims=True)+eps),-cap,cap)
def field(data,idx):
    v=[standard(data[n][idx]) for n in HIST]
    a=[standard(x,eps=.1)for x in data['scores']]
    assert len(a)==10
    b0=.62*v[0]+.1*v[1]+.67*a[0]+.25*a[4]+.11*a[7]+.12*a[1]
    bank=np.stack(v+a+[b0],axis=2)
    assert np.isfinite(bank).all()
    return bank,standard(b0)

def inputs(fold,dose=True):
    assert fold in b.FOLDS
    p=b.FILES/'surface.npz'
    assert sha(p)==SCREEN
    with np.load(p,allow_pickle=False) as z:
        study=z['study'][:b.N];group=z['group'][:b.N]
        assert set(study)==set(b.STUDIES)
        tr=z['training_'+fold];te=z['held_'+fold]
        assert not np.intersect1d(study[tr],study[te]).size and not np.intersect1d(group[tr],group[te]).size
        assert tr.max()<b.N and te.max()<b.N
        h={n:z[n][:b.N] for n in HIST}
        inner=np.zeros((len(tr),len(tr)),bool);seen=np.zeros(len(tr),int)
        for sub in b.FOLDS:
            held=np.isin(tr,z['held_'+sub]);seen+=held.astype(int)
            inner[held]=np.isin(tr,z['training_'+sub])
        assert (seen==1).all() and inner.any(1).all()
        y=z['y'][tr].astype('f')
        assert y.shape==(len(tr),424)
        reg=Box(**{n:z[n] for n in REGION})
        grams={n:z[n][:b.N][:,tr] for n in VIEWS}
    assert sha(INPUT/'nested20.npz')==NESTED
    with np.load(INPUT/'nested20.npz',allow_pickle=False) as z:
        check=z['i_'+fold]
        np.testing.assert_array_equal(np.sort(tr),check)
        np.testing.assert_array_equal(z['i_dev'],np.arange(b.N))
        X,base=field(dict(h,scores=z[fold][:,np.searchsorted(check,tr)]),tr)
        T,seed=field(dict(h,scores=z['dev'][:,te]),te)
    aux=None
    if dose:
        keep=[p+'__'+q for p in ('fingerprint','language','protein','interaction')for q in
             ('combined','contrast','signed','affinity_dose','inhibition_dose','measured')]
        raw=load(b.FILES/'response_basis.npz',DOSE,keep)
        aux=np.stack([standard(raw[k])for k in keep],2)
        assert np.isfinite(aux).all() and aux.shape==(947,424,len(keep))
    return Box(fold=fold,y=y,source=study[tr],group=group[tr],inner=inner,reg=reg,grams=grams,tr=tr,te=te,
               x=X,v=T,anchor=base,seed=seed,aux=aux)

def controls():
    root=KIN/'workstation/packets/ksq_a/workstation/kinase/square_a/review'
    if not root.is_dir():root=INPUT/'square_a/review'
    ans=load(INPUT/'kinbase20.npz',ORIGIN,['learned_dynamic','ppb3_mean','ppb4_max'])
    ans.update(load(root/'combined.npz',RECEPTOR,['receptor','six_seed_repeat']))
    return ans

def observed():
    p=b.FILES/'surface.npz'
    assert sha(p)==SCREEN
    with np.load(p,allow_pickle=False)as z:
        study=z['study'][:b.N];group=z['group'][:b.N]
        assert set(study)==set(b.STUDIES)
        y=z['y'];published=z['published']
        assert y.shape==(947,424)and published.sum()==364
    return Box(y=y,study=study,group=group,published=published)

def graph(reg,kind):
    x=reg.residues;mask=x<20
    n=(mask[:,None]&mask[None,:]).sum(2)
    same=((x[:,None]==x[None,:])&mask[:,None]&mask[None,:]).sum(2)/np.maximum(1,n)
    pocket=.58*reg.relation_pocket+.42*same**2
    base=.25*reg.modern_esm_domain+.29*reg.modern_esm_sites+.31*reg.modern_esm_cavity+.15*reg.modern_esm
    score=.52*pocket+.48*base
    if kind=='control':
        score=.52*pocket+.48*(.25*reg.modern_esm_domain+.29*reg.modern_esm_sites_control+
                       .31*reg.modern_esm_cavity_control+.15*reg.modern_esm)
    if kind=='pocket':score=pocket
    if kind=='domain':score=base
    if kind=='history':score=reg.relation_profile
    if kind=='rewired':
        j=np.random.default_rng(311593).permutation(len(score))
        score=score[j][:,j]
    if kind=='plain':score=np.eye(len(score))
    return np.ascontiguousarray(score,'f')
