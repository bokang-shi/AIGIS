"""Evaluate pre-issued full-catalogue response policies and order-only hybrids."""
from signal_issue22 import BASE,KEYS,anchors,THREADS,sha,save,signed,note,load,log,source,Path,sys,os,time
from signal_issue22 import BALANCED,FRONTIER,SCHEDULE,N
from assessment22 import observations,write
import numpy as np
from concurrent.futures import ThreadPoolExecutor
ANCHORS={'ind':(.7767804918641066,13546,1460,19751,7778,.867082329969084,.8603350962327626),
         'joint':(.8220681329738607,14546,1647,20430,8227,.8949241625840942,.8940906839391295)}
METRICS=('ap','a1','w1','a10','w10','recall','pref')
def run(label,series,indices):
    root=BASE/label;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    head,q,axis,fold=anchors()
    cards={};ranks={}
    for index in indices:
        key=KEYS[index];path=BASE/series/(key+'.json')
        cards[key]=sha(path);r=signed(path,cards[key])
        assert r['inputs']==[BALANCED,FRONTIER] and not r['labels'] and r['plan']==sha(SCHEDULE)
        assert r['algorithm']==sha(Path(__file__).with_name('signal_issue22.py'))
        assert r['index']==index and r['source']['configuration']['source']==source(index)
        x=load(path.with_suffix('.npz'),r['packet'])
        for k,t in {**head,'q':q,'axis':axis,'fold':fold}.items():np.testing.assert_array_equal(x.pop(k),t)
        assert list(x)==r['arms']
        ranks[key]=x
    seal=note(root/'issued.json',dict(code=sha(__file__),forecast=cards,indices=indices,
        inputs=[BALANCED,FRONTIER],plan=sha(SCHEDULE),labels=False,anchor=ANCHORS))
    log('ISSUED',seal)
    obs,s,_,base=observations(q,axis)
    from carrier_eval20 import interval
    p=s.population(obs,np.arange(N),axis)
    np.testing.assert_array_equal(p.fold,fold)
    pos=p.n>0;both=pos&(p.w>0)
    assert pos.sum()==14631 and both.sum()==6119
    masks=dict(ap=pos,recall=pos,pref=both)
    use=np.ones(len(q),bool)
    basic={k:s.measures(p,v)for k,v in head.items()}
    basic['native']=s.measures(p,base)
    assert abs(basic['native']['ap'][pos].mean()-.6719511444110143)<1.e-10
    def row(z,key,arm,mode,ref,vals):
        summary=dict(scope=mode,graph=key,policy=arm,compared=ref)
        stats=basic[ref]
        levels={};votes=[];roles=[]
        for j,k in enumerate(METRICS):
            ix=masks.get(k,use)
            a=z[k].astype('d');d=a-stats[k];gain=d[ix].sum()
            prefix=dict(**summary,metric=k)
            joint=mode!='raw'
            if joint:
                x=a-basic[mode+'__original'][k]
                amount=ANCHORS[mode][j]
                wide={'ap':18164,'recall':18164,'pref':6481}
                value=amount+float(x[ix].sum())/wide.get(k,1)
            else:value=float(a[ix].mean() if k in masks else a.sum())
            levels[k]=value
            if k in ['ap','a10','w10','pref','a1']:
                # CIs are for grouped differences on the eligible later panel.
                # Fixed-list MAP changes are multiplied by 14631 / 18164.
                effect=interval(d[ix],p.g[ix])
                votes.append(dict(**prefix,n=int(ix.sum()),net=float(gain),higher=int((d[ix]>1.e-10).sum()),
                        lower=int((d[ix]< -1.e-10).sum()),**effect))
                for g in range(4):
                    v=ix&(p.fold==g)
                    roles.append(dict(**prefix,role=g,n=int(v.sum()),mean=float(d[v].mean()),net=float(d[v].sum())))
        before=head[ref]if ref in head else base
        different=(before!=vals)
        return dict(**summary,**levels,lists=int(different.any(1).sum()),leaders=int(different[:,0].sum()),
                membership=int((np.sort(before,axis=1)!=np.sort(vals,axis=1)).any(1).sum())),votes,roles
    summary=[];effects=[];roles=[]
    def push(results):
        for level,vote,role in results:
            summary.append(level);effects.extend(vote);roles.extend(role)
    for k,z in basic.items():
        if k=='native':push([row(z,'historical','native','raw','native',base)])
        else:
            mode,what=k.split('__')
            push([row(z,'historical',what,mode,mode+'__latest',head[k])])
    for mode,expected in [('ind',.77692204),('joint',.82221953134)]:
        value=next(r['ap']for r in summary if r['scope']==mode and r['policy']=='latest')
        assert abs(value-expected)<1.e-7,(mode,value,expected)
    for graph,forecasts in ranks.items():
        def score(label):
            y=forecasts[label]
            z=s.measures(p,y)
            if '__'in label:
                mode,key=label.split('__')
                ref=mode+'__latest'
            else:
                mode='raw';key=label;ref='native'
            return row(z,graph,key,mode,ref,y)
        with ThreadPoolExecutor(max_workers=min(THREADS,14))as pool:push(pool.map(score,forecasts))
        log('SCORED',graph,len(forecasts))
    for k in ('ind','joint','raw'):
        high=sorted((v for v in summary if v['scope']==k and v['graph']!='historical'),key=lambda z:-z['ap'])
        for row0 in high[:3]:log('LEAD',k,row0)
    tables={k:write(root,k,v)for k,v in dict(summary=summary,effects=effects,roles=roles).items()}
    h=note(root/'verified.json',dict(job=os.environ['PBS_JOBID'],tables=tables,issued=seal,policies=len(summary),
        panel=N,positive=int(pos.sum()),fixed=21856,forecast_only=3533,held_outcomes=False))
    log('SEALED',h)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],[int(i)for i in sys.argv[3].split(',')])
