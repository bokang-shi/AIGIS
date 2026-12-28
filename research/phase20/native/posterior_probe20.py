"""Round trip through the production-compatible molecular adapter, without labels."""
import os,time,json,argparse
from pathlib import Path
import numpy as np
from posterior_one20 import Independent,NAMES,pin,MODEL,RELEASE
from posterior_issue20 import output,save,sha,INPUT


def fresh(client,words,indices,*,batch):
    mask=np.ones(len(indices),bool)
    res=client.predict(words[indices].tolist(),mask,batch=batch)
    np.testing.assert_array_equal(res.positions,np.arange(len(indices)))
    assert set(res.orders)==set(NAMES)
    return res


def run(source,pin_source):
    begin=time.monotonic()
    out=output()
    here=Path(os.environ['XX'])
    base=here/'results/native'/source
    card=json.loads(pin(base/'summary.json',pin_source).read_text())
    assert card['engine']==RELEASE and card['weights']==MODEL and card['service']==sha(Path(__file__).with_name('posterior_one20.py'))
    with np.load(pin(here/'inputs/native/clean_words_A/original.npz',INPUT))as f:
        keys=f['q']; expression=f['smiles'];roles=f['fold']
        assert f['clear'].all()
    index=np.concatenate([np.flatnonzero(roles==k)[[0,127,2001,-1]]for k in range(4)])
    words=expression[index]
    client=Independent(threads=8)
    assert client.role=='mean'
    x=np.arange(len(index))
    tests={}
    predicted=fresh(client,words,x,batch=8)
    for tag,use,batch in [('reverse',x[::-1],13),('one',x[:1],1),('duplicate',np.r_[x,x[::-1]],7)]:
        other=fresh(client,words,use,batch=batch)
        tests[tag]=0
        for key in NAMES:
            np.testing.assert_array_equal(other.orders[key],predicted.orders[key][use])
            tests[tag]+=int(other.orders[key].size)
    blocked=client.predict([str(words[0]),str(words[0])],np.array([True,False]),batch=1)
    assert not blocked.orders and not len(blocked.positions)and not blocked.use.any()
    # Same frozen backend and molecule bank, now reading only a requested role.
    reference={}
    proof={}
    for k in range(4):
        block=index[roles[index]==k]
        given=client.engine.from_strings(expression[block].tolist(),np.ones(len(block),bool),role=k,batch=3)
        np.testing.assert_array_equal(given.positions,np.arange(len(block)))
        from posterior_one20 import rank
        z=rank(client.api,given.axis,given.head,given.names,given.posterior)
        reference[k]=z
        proof[k]={name:client.api.io.sig(v)for name,v in z.items()}
    save(out/'issued.json',dict(proof=proof,mean={name:client.api.io.sig(v)for name,v in predicted.orders.items()}))
    # Earlier issued orders are read only after the fresh predictions are sealed.
    verified=0
    with np.load(pin(base/'orders.npz',card['packet']))as f:
        np.testing.assert_array_equal(keys,f['q'])
        np.testing.assert_array_equal(roles,f['fold'])
        np.testing.assert_array_equal(client.engine.axis,f['eligible'])
        for k,z in reference.items():
            block=index[roles[index]==k]
            for name in NAMES:
                np.testing.assert_array_equal(f[name][block],z[name])
                verified+=z[name].size
    s=dict(test=sha(__file__),implementation=card['service'],stage=source,issued=sha(out/'issued.json'),
           controls=list(NAMES),roles=[0,1,2,3],fresh='mean',rows=len(index),confirmed=verified,
           parent=pin_source,checks=tests,blocked_count=2,labels=0,earlier_weights=False,
           elapsed=time.monotonic()-begin)
    save(out/'summary.json',s)
    print('Authenticated route',sha(out/'summary.json'),flush=True)


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('stage')
    cmd.add_argument('pin')
    opt=cmd.parse_args()
    run(opt.stage,opt.pin)

