"""Build fully determined first-choice challenges before opening development outcomes."""
from direct_replay22 import h,sha,HERE
from early_issue22 import apply, read_order, ROOT, MODES
import sys
import numpy as np
ANCHOR='9c5e420b54a966f8253665fe33d13546d8f28c93d3cf6ca0deb2730f105cf1ef'
SOURCE='b41ba435b3de38c32c84d66b34724260442fe1a3696b53777a312fbfd3dd2a26'
STUDY='702b5f32568ebe77640a4876cb6e5d1043174bb55af1aa8d0eb7226d0f735563'
PANEL='23f4e3eb3c46443b9c0dc79bb5be5a588cefa0f182611768352a6192a260e902'
PRINCIPAL='vote_3_070_080'


def baseline(m):
    order=read_order(m,'target')
    if m=='joint':
        store=ROOT/'firstA'
        receipt=h.file(h.check(store/'issued.json',ANCHOR))
        codes=h.read(h.check(store/'joint_target.npz',receipt['policies']['joint_target']))
        order=apply(order,codes['council_200_015'])
    return order


def place(order,choice):
    idx=np.arange(len(order))
    assert choice.shape==(len(order),) and choice.min()>=0 and choice.max()<10
    new=order.copy()
    new[idx,0]=order[idx,choice]
    new[idx,choice]=order[idx,0]
    return new


def pairs(ids,forecasts,slate):
    i,j=np.triu_indices(8,1)
    match=slate[:,:,None]==ids[:,None,:]
    rows=np.arange(len(ids))[:,None]
    where=match.argmax(2)
    valid=match.any(2)
    valid&=valid[:,:1].copy()
    valid[:,0]=False
    def relative(k):
        forecast=forecasts[k]
        assert forecast.shape==(len(ids),28) and np.isfinite(forecast).all()
        field=np.zeros((len(ids),8,8),'f')
        field[:,i,j]=forecast
        field[:,j,i]=-forecast
        current=field[rows,where,where[:,0,None]]
        vote=field.sum(2)
        common=(vote[rows,where]-vote[rows,where[:,0,None]]-2.*current)/6.
        return current,common
    choice,committee=relative('choice')
    opposed,profile=relative('opposed')
    a,ca=relative('moment')
    b,cb=relative('forest')
    gain=.5*(a+b)
    robust=np.minimum(a,b)
    witness=.5*(ca+cb)
    heads=dict(vote=(opposed>0)&(committee>0),duo=(opposed>0)&(profile>0),
               gain=(witness>0)&(robust>0),solo=np.ones_like(valid))
    def pick(mask,weight):
        score=np.where(mask&valid,weight,-np.inf)
        return np.where(np.isfinite(score.max(1)),score.argmax(1),0).astype('u1')
    for n in (2,3,5,10):
        top=np.arange(10)<n
        # Confidence only decides eligibility. Preserve earlier order for ties.
        for kind,control in heads.items():
            for threshold,minimum in [(.35,.03),(.70,.08),(1.,.12),(1.5,.18),(2.,.22),(.1,.05)]:
                condition=control&top&(gain>minimum)&(choice>threshold)
                weight=gain+.02*choice+.02*committee
                yield f'{kind}_{n}_{round(100*threshold):03d}_{round(1000*minimum):03d}',pick(condition,weight)
        for name,signal in [('opposition',opposed),('logodds',choice),('margin',gain*10),
                            ('council',committee),('residual',witness*10),
                            ('broad',.44*choice+.16*opposed+3.*gain+.10*committee)]:
            for threshold in (.0,.5,1.,2.):
                yield f'isolated_{name}_{n}_{round(100*threshold):03d}',pick(top&(signal>threshold),signal)


def main(output,units):
    output.mkdir(parents=True,exist_ok=False)
    records={};names=set()
    for key in units:
        assert key.isalnum()
        base=h.OUT.parent/'results/ranking/prospect'/key
        sealed=base/'issued.json'
        info=h.file(sealed);m=info['mode']
        assert m in MODES and info['program']==SOURCE and not info['labels']
        assert info['panel']==PANEL and info['study']==STUDY and info['unit']==key
        v=h.read(h.check(base/'issued.npz',info['packet']))
        for field,pin in info['forecasts'].items():assert h.sig(v[field])==pin
        q=v['q'];h.eq(q,np.delete(np.arange(h.N),15874))
        assert (np.diff(np.sort(v['ids'],1),axis=1)>0).all()
        old=baseline(m)
        tag=(m,info['setting'])
        assert tag not in names
        names.add(tag)
        codes={}
        for name,actions in pairs(v['ids'],v,old[q]):
            assert name not in codes
            out=np.zeros(h.FULL,'u1')
            out[q]=actions
            codes[name]=out
        assert len(codes)==192 and PRINCIPAL in codes
        archive=output/(key+'.npz')
        h.npz(archive,**codes)
        records[key]=dict(fit=sha(sealed),mode=m,setting=info['setting'],start=h.sig(old),
                     actions=sha(archive),count=len(codes))
        print(key,tag,len(codes),np.count_nonzero(codes[PRINCIPAL]),flush=True)
    h.report(output/'sealed.json',dict(labels=False,primary=PRINCIPAL,training=SOURCE,prior=ANCHOR,
             protocol=sha(HERE/'FIRST.md'),operator=sha(__file__),forecasts=records))


if __name__=='__main__':
    assert sys.argv[1].isalnum() and __debug__
    main(ROOT/sys.argv[1],sys.argv[2:])
