"""Molecular API engagement on approved raw structures and explicit rejection."""
import os,sys,time,resource
import numpy as np
import error_issue20 as issue
import error_fields20 as live
from error_issue20 import io,sig,sha,demand,ORIGINAL


def proof(folder,fit,stage,pin,relay,seal):
    start=time.monotonic()
    output=io.directory(io.HOME/io.token())
    params,_=issue.bind(folder,fit)
    client=live.Independent(*params,threads=8)
    source=io.ROOT/'inputs/native/clean_words_A/original.npz'
    demand(sha(source)==ORIGINAL,'Unapproved structure set')
    with np.load(source,allow_pickle=False)as f:
        q,fold,clear,words=[f[k]for k in ('q','fold','clear','smiles')]
    take=np.concatenate([np.flatnonzero(fold==k)[[0,127,2001,-1]]for k in range(4)])
    demand(clear[take].all()and len(np.unique(q[take]))==16,'Unsafe molecular subset')
    def replay(i,n):
        z=client.predict(words[i].tolist(),clear[i],batch=n)
        np.testing.assert_array_equal(z.positions,np.arange(len(i)))
        return dict(**z.orders,candidates=z.candidates,**{"margin_"+k:v for k,v in z.logits.items()})
    def hashes(data):
        return {k:sig(v)for k,v in data.items()}
    mean=replay(take,8)
    repeated={}
    for tag,ix,n in [('single',[0],1),('reversed',np.arange(15,-1,-1),5),
                     ('repeated',np.tile(np.arange(16),2),9)]:
        trial=replay(take[ix],n)
        for k,v in trial.items():np.testing.assert_array_equal(mean[k][ix],v)
        repeated[tag]=dict(margins=sum(v.size for k,v in trial.items()if k.startswith('margin_')),
                           ranks=sum(v.size for k,v in trial.items()if k in live.ORDERS),
                           offers=trial['candidates'].size)
    blocked=client.predict(words[take[:2]].tolist(),np.zeros(2,bool))
    demand(not blocked.orders and not len(blocked.positions)and not blocked.use.any(),'Override')
    omitted={}
    for k in range(4):
        client.c=live.Calibrator(*params,threads=8,role=k)
        client.api.role=k
        section=take[fold[take]==k]
        omitted[k]=(section,replay(section,3))
    issued=io.save(output/'issued.json',dict(training=fit,source=ORIGINAL,model=sha(live.__file__),
         mean=hashes(mean),results={k:hashes(d)for k,(_,d)in omitted.items()}))
    checked=0
    previous=io.note(io.HOME/stage/'summary.json',pin)
    demand(previous['live']==sha(issue.live.__file__)and previous['input']==ORIGINAL and
           previous['training']==fit and previous['weights']==params[-1],'Different service')
    original=io.HOME/stage/'orders.npz'
    demand(sha(original)==previous['packet'],'Wrong output packet')
    with np.load(original,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['q'],q)
        np.testing.assert_array_equal(f['fold'],fold)
        for _,(ix,data)in omitted.items():
            for name,v in data.items():
                if name.startswith("margin_"):continue
                np.testing.assert_array_equal(f[name][ix],v)
                checked+=v.size
    ref=io.note(io.HOME/relay/'summary.json',seal)
    scores=io.HOME/relay/'scores.npz'
    demand(ref['reference']==pin and sha(scores)==ref['packet']and ref['live']==sha(live.__file__),
           'Different calibration')
    margins=0
    with np.load(scores,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['q'],q)
        for k,(ix,data)in omitted.items():
            for mode in live.RANKERS:
                values=f[mode][ix]
                np.testing.assert_array_equal(values,data['margin_'+mode])
                margins+=values.size
    stamp=io.save(output/'summary.json',dict(script=sha(__file__),signature=issued,service=sha(live.__file__),
         checked=checked,margins=margins,relay=seal,comparison=pin,rows=16,vetoed=2,measured=False,mean=repeated,
         elapsed=time.monotonic()-start,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
    print('Fresh reissue',stamp,flush=True)


if __name__=='__main__':proof(*sys.argv[1:])

