"""Build chronological contact panels for a matched omission study.

This independent branch builds measured contacts only. Each held year is
represented by the complete first-report address set, without using signs
in selection. The withheld development year remains an unsigned request.
The transfer study checks pair exposures across calendars and chemistry
roles. A separate published-support control may include rank proposals.
"""
from prospect_unseen22 import *
import receptor_calendar22
def process(d,source,graph0,offers,home,temp,year):
    b=unpack_annual(year,source,d)
    s=collect(d,b,offers,graph0,'measure',['ind','joint'],home,temp)
    keys={}
    for mode in ('ind','joint'):
        key=f'{year}_{mode}_measure'
        header=home/(key+'.json')
        assert sha(header)==s[key]
        doc=json.loads(header.read_bytes())
        info=data(temp/(key+'.npz'),doc['raw'],['rows','target','ab','positions','links'])
        for k,x in info.items():assert digest(x)==doc['outputs'][k]
        keys[mode]=info
    a=keys['ind'];b0=keys['joint']
    for k in ['rows','target','ab','links']:EQ(a[k],b0[k])
    i,j=a['ab'].T
    q=a['rows'][i]
    hit0=np.all(a['positions'][a['ab']]>=0,axis=1)
    hit1=np.all(b0['positions'][a['ab']]>=0,axis=1)
    outcome={}
    for name,scope in [('both',hit0&hit1),('neither',~hit0&~hit1),('joint_only',~hit0&hit1),('ind_only',hit0&~hit1)]:
        outcome[name]=dict(queries=int(np.unique(q[scope]).size),pairs=int(scope.sum()),
           relations=[int(x)for x in (a['links'][scope]>.3).sum(0)])
    return s,dict(queries=int(np.unique(a['rows']).size),contacts=len(a['rows']),pairs=len(i),
            support=outcome,source=b.info.control,examined_signs=0)
def run():
    torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(exist_ok=True,parents=True)
    # Independently retained first-study reference panel for comparison.
    other,_=folder('rkRateA')
    if (other/'analysis.json.gz').is_file():
        import shutil
        shutil.copyfile(other/'analysis.json.gz',home/'analysis.json.gz')
    else:receptor_calendar22.run()
    d=registered();source=readout('rkGraphA',d);assert source.digest==AGG
    offers={mode:candidates('rkDuel'+code,d,mode=='joint')for mode,code in [('ind','A'),('joint','B')]}
    completed={};evidence={}
    with threadpool_limits(limits=1):
        graph0=graph(d,NS(transfer='real'))
        dates=list(range(FUTURE,START-1,-1))
        with ThreadPoolExecutor(max_workers=min(10,int(os.environ['THREADS'])))as pool:
            jobs={pool.submit(process,d,source,graph0,offers,home,temp,year):year for year in dates}
            for future in as_completed(jobs):
                s,result=future.result()
                completed.update(s);evidence[str(jobs[future])]=result
    path=home/'universe.json'
    record(path,dict(graph=AGG,source=recipe(),calendar=d.pin,parameters=dict(dates=dates,scope='measure'),
           frames=completed,role=INCUMBENT,addresses=PACK,job=os.environ['PBS_JOBID'],release=os.environ['REL'],
           years=evidence,program=sha(Path(__file__)),calibration=sha(home/'analysis.json.gz')))
    log('complete',sha(path),len(completed))
if __name__=='__main__':run()
