"""Raw molecular checks for a separately screened fresh panel and held roles.

The two identity vetoes are monotone. The full support cannot score its own
training molecules. Deliberately skip any response measurements here.
"""
import sys,resource,time
import numpy as np
import chemistry_audit20 as check
import chemistry_clear20 as veto
import chemical_issue20 as issue
from chemical_issue20 import io,live,sha,sig,demand,ORIGINAL

GUARD='nDevGuard/0b31f4e9d662d829/346171.pbs-8'
PIN='df8de52637cc31a5f8e6856935610132acdd1aa9fbdb58923157e99e72cb0be0'


def report(folder,fit,source,issued):
    start=time.monotonic()
    out=io.directory(io.HOME/io.token())
    parameters,_=issue.bind(folder,fit)
    guard=io.note(io.HOME/GUARD/'summary.json',PIN)
    registry=io.note(io.HOME/GUARD/'guards.json',guard['guards'])
    demand(guard['script']==sha(check.__file__) and registry['method']==sha(veto.__file__),
           'Different screening policy')
    api=live.Independent(*parameters,threads=10)
    launcher,examples=check.canonical()
    bank=launcher.history()
    def review(words,permission,role):
        fp=api.api.engine.generator.chemistry(words)
        raw,neutral=api.api.api.aliases.keys(words,fp)
        index=veto.Guard(io.HOME/GUARD/(str(role)+'.npz'),registry['keys'][str(role)])
        return index.check(raw,neutral,fp,permission)
    def score(words,clear,batch):
        obj=api.predict(words,clear,batch=batch)
        demand(not (obj.use&~clear).any(),'Caller clearance bypassed')
        np.testing.assert_array_equal(np.flatnonzero(obj.use),obj.positions)
        return obj.use,dict(**obj.orders,candidates=obj.candidates,
                            **{'margin_'+k:v for k,v in obj.logits.items()})
    fp=api.api.engine.generator.chemistry(examples)
    raw,neutral=api.api.api.aliases.keys(examples,fp)
    permitted=review(examples,launcher.clearance(raw,neutral,fp,bank),'mean')
    allowed,mean=score(examples,permitted,9)
    demand(sig(allowed)==guard['authorized']and allowed.sum()==14,'Unexpected example scope')
    initial=time.monotonic()-start
    repeats={}
    for label,take,batch in [('one',np.flatnonzero(allowed)[:1],1),('reverse',np.arange(21,-1,-1),7),
                              ('duplicate',np.tile(np.arange(22),2),11)]:
        use,values=score([examples[i]for i in take],permitted[take],batch)
        np.testing.assert_array_equal(use,allowed[take])
        restore=np.searchsorted(np.flatnonzero(allowed),take[use])
        for k,v in mean.items():np.testing.assert_array_equal(v[restore],values[k])
        repeats[label]=dict(rows=int(use.sum()),positions=sum(v.size for k,v in values.items()
               if k in live.ORDERS),margins=sum(v.size for k,v in values.items()if k.startswith('margin_')))
        print('Verified mean',label,round(time.monotonic()-start,2),flush=True)
    with np.load(check.primary.pin(io.ROOT/'inputs/native/clean_words_A/original.npz',ORIGINAL),
                 allow_pickle=False)as f:
        q,fold,clear,words=[f[k]for k in ('q','fold','clear','smiles')]
    selectors=np.concatenate([np.flatnonzero(fold==k)[[0,127,2001,-1]]for k in range(4)])
    approved=review(words[selectors].tolist(),clear[selectors],'mean')
    demand(clear[selectors].all()and not approved.any(),'Own chemistry served')
    disabled=api.predict(words[selectors].tolist(),approved)
    demand(not disabled.orders and not len(disabled.positions),'Refusal contract')
    results={}
    for k in range(4):
        api.c=live.Calibrator(*parameters,threads=10,role=k)
        api.api.role=k
        ix=selectors[fold[selectors]==k]
        expressions=words[ix].tolist()
        ok=review(expressions,clear[ix],k)
        demand(ok.all(),'Omitted reference rejected')
        use,data=score(expressions,ok,3)
        demand(use.all(),'Molecular clearance different')
        results[k]=(ix,data)
    def hashes(data):return {name:sig(field)for name,field in data.items()}
    submission=io.save(out/'issued.json',dict(examples=check.SPELL,guards=PIN,source=ORIGINAL,
          model=fit,summary=hashes(mean),serving_time=initial,identity=sig(allowed),
          omitted={k:hashes(data)for k,(_,data)in results.items()}))
    # Only now open predictions which were not used by this caller.
    ref=io.note(io.HOME/source/'summary.json',issued)
    demand(ref['training']==fit and ref['live']==sha(live.__file__),'Crossed estimator')
    matched=0
    with np.load(check.primary.pin(io.HOME/source/'orders.npz',ref['packet']),allow_pickle=False)as ranks,\
         np.load(check.primary.pin(io.HOME/source/'scores.npz',ref['scores']),allow_pickle=False)as margins:
        for file in (ranks,margins):
            np.testing.assert_array_equal(file['q'],q)
            np.testing.assert_array_equal(file['fold'],fold)
        for k,(ix,data)in results.items():
            for name,v in data.items():
                table=margins[name[7:]] if name.startswith('margin_')else ranks[name]
                np.testing.assert_array_equal(table[ix],v)
                matched+=v.size
    note=dict(source=ORIGINAL,script=sha(__file__),service=sha(live.__file__),comparison=issued,
        weights=parameters[-1],seals=submission,guard=PIN,fresh=check.SPELL,
        labels=False,aliases=int(allowed.sum()),examples=len(examples),unique=guard['unique'],
        checks=repeats,refused=len(selectors),held=len(selectors),matched=matched,
        setup_and_fresh=initial,runtime=time.monotonic()-start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Kernel interface',io.save(out/'summary.json',note),flush=True)


if __name__=='__main__':report(*sys.argv[1:])

