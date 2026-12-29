"""Cross the molecular information in the recipient, sender and learned edge."""
import sys,os,time,json,gc
from pathlib import Path
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import load,save,signed,note,log,HOME,sha,provenance
XX=Path(os.environ['XX'])
MOLECULAR=XX/'results/native/nAxisIssue/6831dbd67c576069/frozen'
AXES='ba08779c3347fc52e3d79e589420ea6c035b18ccb453ebe78c6458164e02e7dc'
EARLIER=XX/'results/joint/molecular_alignment/2091d7eb6f254a8a/frozen'
SIG=['c61fa8d48ccac1744c4b674951c8af94dba1ef850617901b87bbebd08f1b6114',
     'caad6843289cbaab93891985a895b5f481c08767931d15dce3556ab0dc2680b8',
     'df5da07e7a79f65d33e087bff88e041dc13a5792910a3ae6974bf4a769877bf1',
     '3444926b2ff68352a288c1a5b4e6040b58c4c4e43d89143568db870cca1482d5']
LAYOUTS=('official','hash96','near96','spread96','hash512')
MOLECULES=('retained','direct','annotated','permuted','assay','aligned','shuffled')
TRANSPORT='c8d5e3482b254ff33e155a80ded5979a793a184af34cefba46efaaf306d8d294'
BASE=HOME/'results/joint'

def transport():
    root=XX/'releases/2091d7eb6f254a8a/joint'
    assert sha(root/'two_step20.py')==TRANSPORT
    sys.path.insert(0,str(root))
    import two_step20 as backend
    assert sha(backend.__file__)==TRANSPORT
    return backend

def sources(series,k,mode):
    p=BASE/series/str(k)
    stamp=sha(p/'summary.json')
    meta=signed(p/'summary.json',stamp)
    assert meta['role']==k and not meta['test_labels_used']
    d=load(p/(mode+'.npz'),meta['held'][mode]['packet'])
    assert np.array_equal(d['bucket'][d['left']],d['bucket'][d['right']])
    return d,stamp

def features(offers,logit,axis):
    indices=np.searchsorted(axis,offers)
    np.testing.assert_array_equal(axis[indices],offers)
    p=expit(logit.astype('d'));mass=p.sum(1)
    assert (mass>0).all()
    matrix=np.zeros((len(p),len(axis)),'f')
    matrix[np.arange(len(p))[:,None],indices]=(p/mass[:,None]).astype('f')
    order=np.take_along_axis(offers,np.argsort(-logit,axis=1,kind='stable')[:,:10],axis=1)
    return matrix,order

def top(x,axis):
    assert np.isfinite(x).all() and x.shape[1]==len(axis)
    v=np.partition(x,x.shape[1]-10,axis=1)[:,-10,None]
    row,col=np.where(x>=v)
    valid=np.bincount(row,minlength=len(x))==10
    ret=np.empty((len(x),10),'i2')
    if valid.any():
        idx=col[valid[row]].reshape(-1,10)
        values=np.take_along_axis(x[valid],idx,1)
        ret[valid]=np.take_along_axis(idx,np.argsort(-values,axis=1,kind='stable'),1)
    if not valid.all():ret[~valid]=np.argsort(-x[~valid],axis=1,kind='stable')[:,:10]
    return axis[ret].astype('i2')

def graphs(t,d):
    owner,compact,which=np.unique(d['owner'],return_index=True,return_inverse=True)
    which=which.ravel().astype('i4')
    a,b,r=d['left'],d['right'],d['rank']
    rows=np.unique(b)
    assert len(rows)==len(np.unique(which[rows]))
    compact[which[rows]]=rows
    assert not (which[a]==which[b]).any()
    choices=np.full((len(which),48),-1,'i4')
    choices[a,r]=b
    assert (choices>=0).sum()==len(a)
    for label in ('main','move','base','chem24','tanimoto','active','no_conflict','shared_sign','rare',
                  'simple','uniform','confidence','chemistry','signed','intersection','negative','rare_context','select'):
        use=choices.copy()
        if label=='simple':
            use[:,5:]=-1;v=np.full(len(a),.5)
        elif label=='uniform':
            use[:,24:]=-1;v=np.full(len(a),.5)
        elif label=='chemistry':
            use[:,24:]=-1;v=d['direct'][:,7].astype('d')
        elif label=='confidence':v=np.sqrt(d['main']*d['active'])
        elif label=='signed':v=d['main']*(.5+.5*d['shared_sign'])
        elif label=='intersection':v=np.sqrt(d['main']*d['move'])
        elif label=='negative':v=d['main']*(.45+.55*d['no_conflict'])
        elif label=='rare_context':v=np.minimum(1.,.8*d['main']+.5*d['rare'])
        elif label=='select':v=np.sqrt(d['main']*d['no_conflict'])
        else:
            v=d[label]
            if label=='chem24':use[:,24:]=-1
        edge=np.zeros(use.shape,'d');edge[a,r]=np.clip(v,0.,1.)
        edge[use<0]=0.
        front=t.transition(which,compact,use,edge)
        yield label,front

def molecules(d,k):
    meta=signed(MOLECULAR/'summary.json',AXES)
    assert meta['written']=='16d1e32b1d1ee80a5122aa34e1f429c37a958e10e6e651214ddd6ccf6a6720a0'
    assert not meta['legacy'] and not meta['labels'] and set(meta['channels'])==set(MOLECULES)
    file=MOLECULAR/'orders.npz';assert sha(file)==meta['written']
    with np.load(file,allow_pickle=False) as z:
        q=d['q'];r=np.searchsorted(z['q'],q)
        np.testing.assert_array_equal(z['q'][r],q)
        assert (z['fold'][r]==k).all()
        v={};axis=z['eligible']
        for tag in MOLECULES:
            v[tag]=features(z['offers_'+tag][r],z['logits_'+tag][r],axis)
            np.testing.assert_array_equal(v[tag][1],z[tag][r])
    return v,axis

def reference(k,q,axis,orders,mode='official'):
    layout='whole' if mode=='official' else mode
    pins=json.loads(Path(__file__).with_name('whole20.json').read_text())
    name=f'late_{k}_{layout}'
    rec=signed(EARLIER/(name+'.json'),pins[name])
    assert rec['molecular']==AXES
    ref=load(EARLIER/(name+'.npz'),rec['packet']['packet'])
    np.testing.assert_array_equal(q,ref['q']);np.testing.assert_array_equal(axis,ref['eligible'])
    out={}
    for tag in MOLECULES:
        dst=orders[tag+'__main__'+tag]
        np.testing.assert_array_equal(orders[tag],ref[tag])
        out[tag]=int((dst!=ref[tag+'_joint']).sum())
    return out

def run(slot,series,destination,supply=sources):
    k=(slot-1)%4;mode=LAYOUTS[(slot-1)//4]
    start=time.monotonic()
    t=transport()
    folder=BASE/destination;folder.mkdir(exist_ok=True,parents=True)
    p=folder/f'{k}_{mode}.npz'
    d,stamp=supply(series,k,mode)
    inputs,axis=molecules(d,k)
    receipt=provenance(__file__)
    orders={k:o for k,(v,o)in inputs.items()}
    assert len(axis)==2117
    evidence={}
    for tag,front in graphs(t,d):
        role=tag in ('main','move','base','chem24')
        extra=tag in ('main','move','chem24')
        keys=MOLECULES if role else ('retained',)
        if tag in ('simple','uniform','chemistry'):jump=None
        else:jump=t.route(front,front)
        for speaker in keys:
            p0,ord0=inputs[speaker]
            sent=t.advance(p0,front,jump) if jump is not None else front.op@p0
            targets=[speaker]
            if extra:
                for left,right in [('annotated','permuted'),('aligned','shuffled')]:
                    if speaker==left:targets.append(right)
                    if speaker==right:targets.append(left)
            for dest in targets:
                p1,order=inputs[dest]
                new=top(t.mix(p1,front.trust,sent),axis)
                new[front.trust==0]=order[front.trust==0]
                orders[dest+'__'+tag+'__'+speaker]=new
            if tag in ('main','move','base','chem24','active','confidence','signed') and speaker=='retained':
                # Preserve the continuous distribution for mixture analysis
                # only on the current, already supplied library.
                same=front.op@p0
                orders['one_'+tag]=top(t.mix(p0,front.trust,same),axis)
                orders['one_'+tag][front.trust==0]=ord0[front.trust==0]
                # Compare a conservative pool that keeps the molecular leader.
                pooled=orders[speaker+'__'+tag+'__'+speaker]
                head=ord0[:,:1]
                tmp=np.c_[head,pooled]
                rank=np.where(tmp==head,100.,np.arange(11,dtype=float)[None,:])
                rank[:,0]=0.
                orders['protect_'+tag]=np.take_along_axis(tmp,np.argsort(rank,axis=1,kind='stable')[:,:10],axis=1)
        evidence[tag]=dict(mean=float(front.trust.mean()),active=int((front.trust>0).sum()))
        del jump,sent
    assert all(np.isin(o,axis).all() and (np.diff(np.sort(o,1),axis=1)>0).all() for o in orders.values())
    checksum=save(p,q=d['q'],bucket=d['bucket'],axis=axis,**orders)
    controls=reference(k,d['q'],axis,orders,mode)
    proof=note(p.with_suffix('.json'),dict(**receipt,plan=sha(Path(__file__).with_name('CONTACT_STUDY.md')),
         registration=AXES,contact=series,weights=stamp,k=k,layout=mode,members=len(d['q']),packet=checksum,
         control_differences=controls,operator=TRANSPORT,orders=len(orders),trust=evidence,labels=False,
         seconds=time.monotonic()-start))
    log('RECEIPT',k,mode,proof,'CONTROL',controls)
    if controls:assert not any(controls.values()),controls
if __name__=='__main__':run(int(os.environ['SLOT']),*sys.argv[1:])
