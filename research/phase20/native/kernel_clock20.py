"""Paired CPU costs for a resident and a lower-memory calibration process."""
import sys,resource,os,time,subprocess
from pathlib import Path
import numpy as np
import kernel_resident20 as fast
import chemical_probe20 as reference
from chemical_probe20 import issue,io,sha,sig,demand,live,check,veto
from threadpoolctl import threadpool_limits

FOLDER='nDualFit/c5c553cc85773776/346144.pbs-8'
PIN='f7682e62743da1ddb4e53b0ece67d33725169ec45b8fd8a99556349a8acdd578'
TRIAL='nDualLive/d59e194bc5e6bf5e/346206.pbs-8'
SIGNED='ce90e660f59793c756677e520d7f2be8b333d8c08cd8d9067207a28a9e09d648'
ROOT=io.HOME/io.token()


def one(mode):
    start=time.monotonic()
    parameters,_=issue.bind(FOLDER,PIN)
    receipt=io.note(io.HOME/reference.GUARD/'summary.json',reference.PIN)
    registry=io.note(io.HOME/reference.GUARD/'guards.json',receipt['guards'])
    guard=veto.Guard(io.HOME/reference.GUARD/'mean.npz',registry['keys']['mean'])
    requester,words=check.canonical()
    bank=requester.history()
    base=check.primary.Independent(threads=10)
    after_history=time.monotonic()
    module={'resident':fast,'plain':live}[mode]
    scorer=module.Calibrator(*parameters,threads=10,role='mean')
    ready=time.monotonic()
    def invoke(records,batch):
        begin=time.monotonic()
        fp=base.engine.generator.chemistry(records)
        raw,neutral=base.api.aliases.keys(records,fp)
        clear=guard.check(raw,neutral,fp,requester.clearance(raw,neutral,fp,bank))
        f=base.engine.offer(fp,raw,neutral,clear,batch=batch,role='mean')
        demand(f.use.any()and not np.any(f.use&~clear),'Caller permission changed')
        ranked=time.monotonic()
        z=scorer.rank(f.fp,f.axis,f.head,f.names,f.posterior)
        end=time.monotonic()
        values=dict(**z.orders,candidates=z.candidates,**{'margin_'+k:v for k,v in z.logits.items()})
        return f.use,values,dict(seconds=end-begin,chemistry=ranked-begin,ranking=end-ranked,number=len(records),
                               approved=len(f.positions),fields=len(values))
    def emit(name,t):
        print('Clock',mode,name,t['number'],round(t['seconds'],3),round(t['ranking'],3),flush=True)
    ok,data,t=invoke(words,9)
    emit('first',t)
    trials={'first':t}
    demand(len(words)==22 and ok.sum()==14 and sig(ok)==receipt['authorized'],'Wrong panel')
    touched={}
    for key,ix,batch in [('single',np.flatnonzero(ok)[:1],1),('reverse',np.arange(21,-1,-1),7),
                         ('duplicate',np.tile(np.arange(22),2),11),('warm',np.arange(22),9)]:
        selected,z,t=invoke([words[i]for i in ix],batch)
        emit(key,t)
        trials[key]=t
        np.testing.assert_array_equal(selected,ok[ix])
        take=np.searchsorted(np.flatnonzero(ok),ix[selected])
        for tag,v in z.items():np.testing.assert_array_equal(v,data[tag][take])
        touched[key]=sum(v.size for v in z.values())
    d=dict(startup=after_history-start,model_setup=ready-after_history,
       cold=ready-start+trials['first']['seconds'],seconds=time.monotonic()-start,cases=touched,
       receipt=PIN,clearance=reference.PIN,authorized=sig(ok),control=sha(module.__file__),
       first={k:sig(v)for k,v in data.items()},trials=trials,bytes_held=int(getattr(scorer,'memory',0)),
       peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Worker',mode,io.save(ROOT/(mode+'.json'),d),flush=True)


def math_check():
    test=fast.Product(8)
    rng=np.random.default_rng(27651)
    count=0
    for m in (1,15,31,872,9161,10000):
        g=rng.integers(0,65536,size=(9,m),dtype='u2')
        x=rng.integers(-32768,32768,size=(41,m),dtype='i2')
        g[0]=65535
        g[1]=0
        x[0]=-32768
        x[1]=32767
        x[2]=0
        out=test(g,x)
        np.testing.assert_array_equal(out,g.astype('i8')@x.astype('i8').T)
        count+=out.size
    return count


def run():
    home=io.directory(ROOT)
    tests=math_check()
    receipts={};details={}
    for name in ('plain','resident'):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),name],check=True)
        path=home/(name+'.json')
        receipts[name]=sha(path)
        details[name]=io.note(path,receipts[name])
    old=io.note(io.HOME/TRIAL/'summary.json',SIGNED)
    output=io.note(io.HOME/TRIAL/'issued.json',old['seals'])
    demand(details['plain']['first']==details['resident']['first']==output['summary'],'Different forecasts')
    demand(details['plain']['cases']==details['resident']['cases'],'Different scope')
    result=dict(script=sha(__file__),base=sha(live.__file__),fast=sha(fast.__file__),kernel=fast.KERNEL,
       source=SIGNED,hardware='Linux CPU',threads=10,order=['plain','resident'],tests=tests,
       guard=reference.PIN,outputs=receipts,modes=details,labels=False,example=check.SPELL)
    print('Verified resident fit',io.save(home/'summary.json',result),flush=True)


if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'),threadpool_limits(10,user_api='openmp'):
        if len(sys.argv)==1:run()
        else:one(sys.argv[1])
