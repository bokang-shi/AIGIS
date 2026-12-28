"""Historical target-specific witnesses over fixed role rankings. No receiver outcomes."""
from gate20 import prior, np, HOME, ROOT, LATE, PIN, DENSE, read, references, historical, candidates, compare, code
from pathlib import Path
from scipy.special import expit
import os,json,time
STORE=HOME/'results/biology/fixed_a'
OLD='a63e621aca3a88c1942446b82141a90f9c59bb43d27da5aa8bbd6498987ec693'
DECK='3ab55c4ae769fb61aeeb54ef3086a0ce4e3e3aac1b5586e24f967a9297643553'
ORDER='d816bbaf9c1ff26f13164816524a566b5f24b0456b602fec063586690d7927ac'
JOINT={'whole_0':'2cc236e9f83d3b9849ad0f1482ff5c65a3c3aea2c76c9d9d083db16b18ae1efb',
       'whole_1':'93d2d318ad9b3a3e18e0e8f8baac5eea4cbc6e710d75c83e26368f5c569ac1e3',
       'whole_2':'9b205eb9e0da4d34c49231eb41cd3ad75f2552b304468ceb0e195202f9b02b75',
       'official_3':'cda564afeb09ba8c415c8cad4cb2cd0d03f94205fce1d9acfa6e4fc636bc798a'}

def lineage():
    return dict(registered=OLD,deck=DECK,orders=ORDER,joint=JOINT,control=PIN,source=code(),
        experiment=prior.sha(Path(__file__)),plan=prior.sha(Path(__file__).with_name('FIXED.md')))
def incoming():
    base=HOME/'results/ranking/slate_a/review_3'
    receipt=json.loads(prior.verify(base/'sealed.json',DECK).read_text())
    assert receipt['archive']==ORDER and not receipt['labels']
    with np.load(prior.verify(base/'orders.npz',ORDER))as z:
        q=z['q'];axis=z['ids'];fold=z['fold']
        data=dict(priority=z['earlier'],turnover=z['start'],slate=z['union__late'])
    assert len(axis)==2117 and (np.diff(axis)>0).all()
    np.testing.assert_array_equal(np.setdiff1d(np.arange(18324),[15874]),q)
    base=HOME/'results/joint/choice/a798e68ca30ce5a0/342694.pbs-8'
    y=np.full((18324,10),-1,'i2');role=np.full(len(y),-1,'i2')
    for i,(key,h)in enumerate(JOINT.items()):
        with np.load(prior.verify(base/(key+'.npz'),h))as z:
            idx=z['address']
            assert (y[idx]<0).all()
            y[idx]=z['previous']^z['either'];role[idx]=i
    assert (y>=0).all()
    np.testing.assert_array_equal(role[q],fold)
    data['joint']=y[q]
    for k,o in data.items():
        assert np.isin(o,axis).all() and o.shape==(len(q),10)and (np.diff(np.sort(o,1),axis=1)>0).all(),k
        data[k]=np.searchsorted(axis,o)
    return q,axis,fold,data,y[15874]

def rank(v,mask):
    return np.argsort(-np.where(mask,v,-np.inf),axis=1,kind='stable')[:,:10]

def policies(axis,old,mask,pred,signed,sham,active,weak):
    d,p,s,c=np.moveaxis(pred,2,0)
    eta=np.clip((active-.40)/.30,0,1)
    good=np.minimum(np.clip((active-.24)/.26,0,1),np.clip((active-weak)/.15,0,1))
    bad=np.minimum(np.clip((weak-.24)/.26,0,1),np.clip((weak-active)/.15,0,1))
    net=good-bad
    v=(1-eta)*p+eta*d
    risk=np.sqrt(v*c)
    control=np.sqrt(((1-eta)*s+eta*d)*c)
    rr=np.arange(len(p))[:,None]
    ix=(rr,old)
    limit=np.zeros_like(mask)
    limit[ix]=True
    support=expit(signed).astype('f')
    model=good*(.5+.5*support)-bad*(1.-.5*support)
    def replace(source,advantage,amount,protect=3):
        # A candidate outside the ten receives no retention bonus.
        # Incumbent rank has reciprocal utility and is guaranteed above the specified depth.
        x=source/np.maximum(source.max(1,keepdims=True),1.e-10)
        val=x*np.exp(amount*advantage)
        val[ix]+=(np.arange(1,11)**-1.1)[None,:]
        val[rr,old[:,:protect]]=np.arange(30,30-protect,-1)
        return rank(val,mask)
    def trade(signal,defect,protect=3,cap=2):
        # Replace up to cap weakly supported incumbents, keeping every other position intact.
        # Outside alternatives must themselves be among the signal's ten, on the common axis.
        val=signal*np.exp(-1.6*defect)
        pool=rank(val,mask)
        vacant=~limit[rr,pool]
        entrants=np.take_along_axis(pool,np.argsort(~vacant,1,kind='stable'),1)
        ex=defect[ix].copy()
        ex[:,:protect]=-1.
        # Prefer a later slot in a tie.
        order=9-np.argsort(-ex[:,::-1],1,kind='stable')
        result=old.copy()
        for k in range(cap):
            j=order[:,k:k+1];a=old[rr,j];b=entrants[:,k:k+1]
            harmful=defect[rr,a]>.24
            enough=(val[rr,b]*1.6>=val[rr,a])
            ok=harmful & enough & (vacant.sum(1,keepdims=True)>k) & (defect[rr,b]<.12)
            result[rr,j]=np.where(ok,b,a)
        return result
    def head(benefit,weight):
        # Move at most one of the next two to the front, preserving the membership and tail.
        z=benefit[rr,old[:,:3]]
        leader=(weight*z-np.log(np.arange(1,4))[None,:]).argmax(1)
        perm=np.stack([np.array([0,1,2]),np.array([1,0,2]),np.array([2,0,1])])[leader]
        x=old.copy();x[:,:3]=old[rr,perm]
        return x
    rows={'base':old,'retention':replace(risk,-bad,1.6),'tail7':replace(risk,-bad,1.6,7),
        'identity':replace(control,-bad,1.6),'activity':replace(risk,net,1.6),
        'absolute':replace(risk,0.*net,1.6),'opposite':replace(risk,-good,1.6),
        'assay':replace(risk,model,1.6),'rank_only':rank((np.where(limit,risk,0.)+1e-7)*np.exp(net),limit),
        'exchange':trade(risk,bad),'one':trade(risk,bad,protect=5,cap=1),
        'binding':trade(risk,bad*(1.-support)),'conditional':trade(risk,1.-support),
        'sign_control':trade(risk,expit(-sham)),'chemical':trade(d,bad),'pair':trade(control,bad),
        'witness':trade(np.maximum(active,1.e-7),bad),
        'leader':head(net,1.55),'sign':head(support,1.55),'reversed':head(-net,1.55),'tempered':head(model,1.2)}
    rows['both']=rows['exchange'].copy();rows['both'][:,:3]=rows['leader'][:,:3]
    for name,v in rows.items():
        assert v.shape==old.shape and (np.diff(np.sort(v,1),axis=1)>0).all(),name
        assert np.all(mask[rr,v])
        if name in ('leader','sign','reversed','tempered','rank_only'):
            np.testing.assert_array_equal(np.sort(v,1),np.sort(old,1))
        elif name!='both':np.testing.assert_array_equal(v[:,:3],old[:,:3])
    return {key:axis[val]for key,val in rows.items()}

def main():
    start=time.monotonic()
    q,axis,fold,old,blocked=incoming()
    capture={};out=STORE/os.environ['PBS_JOBID'];out.mkdir(exist_ok=False,parents=True)
    scan=prior.kernel();bank=historical();ref=references('late',axis)
    for k in range(4):
        ix=np.flatnonzero(fold==k)
        ids,fp,t,prob,stamp=read('late',k)
        np.testing.assert_array_equal(q[ix],ids);np.testing.assert_array_equal(t,axis)
        file=Path(os.environ['SCR'])/'joint'/DENSE/f'{k}.npz'
        with np.load(prior.verify(file,stamp))as z:
            sign=z['assigned_sign'];sham=z['permuted_sign']
        assert np.isfinite(sign).all()and np.isfinite(sham).all()
        use=candidates(prob)
        for m,v in old.items():use[np.arange(len(ix))[:,None],v[ix]]=True
        a,w=compare(fp,use,bank,ref,scan)
        outputs={}
        for j in range(0,len(ix),160):
            ii=np.arange(len(ix))[j:j+160]
            args=[u[ii]for u in (use,prob,sign,sham,a,w)]
            for key,order in old.items():
                entry=order[ix[ii]]
                test=policies(axis,entry,*args)
                if j==0:
                    for cases in (np.array([0]),np.arange(15)[::-1]):
                        z=policies(axis,entry[cases],*[x[cases]for x in args])
                        for name,values in z.items():np.testing.assert_array_equal(values,test[name][cases])
                for name,r in test.items():
                    tag=key+'__'+name
                    if tag not in outputs:outputs[tag]=np.empty((len(ix),10),'i2')
                    outputs[tag][ii]=r
        path=out/f'role{k}.npz'
        with path.open('xb')as f:np.savez_compressed(f,q=ids,axis=t,**outputs)
        capture[str(k)]=dict(rows=len(ix),digest=prior.sha(path),entry=stamp,volume=int(use.sum()))
        print('ISSUED',k,len(ix),len(outputs),int(use.sum()),round(time.monotonic()-start,1),flush=True)
    (out/'sealed.json').write_text(json.dumps(dict(artifacts=capture,source=lineage(),methods=list(outputs),
      labels=False,trained=False,singleton=4*len(outputs)*10,reversed=4*len(outputs)*15*10),sort_keys=True))
    print('SEALED',prior.sha(out/'sealed.json'))
if __name__=='__main__':main()
