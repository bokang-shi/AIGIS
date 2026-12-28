"""Fresh no-protein-graph smoke for the fitted direct replacement control."""
from pathlib import Path
import os,time,sys,resource
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_axis_issue20 as issue
import local_only20 as local
import chemistry_audit20 as registration
import chemistry_clear20 as coverage
from tail_score20 import sha,sig,demand
from chemical_axis_issue20 import io,axes,service

SCREEN='nDevGuard/0b31f4e9d662d829/346171.pbs-8'
SHA='df8de52637cc31a5f8e6856935610132acdd1aa9fbdb58923157e99e72cb0be0'


def run(folder,pin):
    start=time.monotonic()
    destination=io.directory(io.HOME/io.token())
    manifest,_,resources=issue.open_fit(folder,pin)
    registry=io.note(io.HOME/SCREEN/'summary.json',SHA)
    clearance=io.note(io.HOME/SCREEN/'guards.json',registry['guards'])
    demand(clearance['method']==sha(coverage.__file__)and registry['script']==sha(registration.__file__),
           'Changed identity gate')
    requester,examples=registration.canonical()
    upstream=requester.history()
    gate=coverage.Guard(io.HOME/SCREEN/'mean.npz',clearance['keys']['mean'])
    agent=local.Direct(10)
    model=service.Bench(*resources,threads=10,role='mean',arms=('direct',))
    def submit(take,batch):
        words=[examples[i]for i in take]
        fp=agent.generator.chemistry(words)
        a,b=agent.api.aliases.keys(words,fp)
        approved=gate.check(a,b,fp,requester.clearance(a,b,fp,upstream))
        forecasts=agent.predict(words,approved,role='mean',batch=batch)
        demand(not (forecasts.use&~approved).any() and forecasts.names==('direct',),
               'Not direct-only chemistry')
        output=model.rank(forecasts.fp,forecasts.axis,forecasts.head,forecasts.names,forecasts.posterior)
        result=dict(scores=output.logits['direct'],nominees=output.offers['direct'],**output.orders)
        return forecasts.use,result
    ok,first=submit(np.arange(22),7)
    demand(sig(ok)==registry['authorized']and ok.sum()==14,'Different approved population')
    initial=time.monotonic()-start
    repeats={}
    for name,take,batch in [('singleton',np.flatnonzero(ok)[-1:],1),('reversed',np.arange(21,-1,-1),12),
                            ('repeated',np.repeat(np.arange(22),2),19)]:
        use,v=submit(take,batch)
        np.testing.assert_array_equal(use,ok[take])
        ix=np.searchsorted(np.flatnonzero(ok),take[use])
        for tag,a in first.items():
            np.testing.assert_array_equal(a[ix],v[tag])
        repeats[name]=dict(rows=int(use.sum()),positions=sum(v[t].size for t in ['direct','direct96']),
                            nominees=v['nominees'].size,scores=v['scores'].size)
    note=dict(script=sha(__file__),model=pin,weights=manifest['manifest'],service=sha(service.__file__),
        feature=sha(local.__file__),guard=SHA,initial=initial,elapsed=time.monotonic()-start,
        inputs=registration.SPELL,approval=sig(ok),count=int(ok.sum()),labels=False,legacy=False,
        protein=False,peer=False,role='mean',matched=repeats,output={k:sig(v)for k,v in first.items()},
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Direct only',io.save(destination/'summary.json',note),flush=True)


if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*sys.argv[1:])
