"""Grade frozen matched-source ECFP4 comparators on the six historical panels."""
import os,sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.special import expit
from six19 import load,sha,save,source_controls,totals,DESC
from review19 import view,table,contrast,KEYS
from transport22 import axes,STAMP
ROOT=Path(os.environ['XXII'])
SOURCE='2a7665dd6c987bc8cf581892f651161023ed7a3f5a0cd2d21fd5675f565c4fe0'
CARD='fe2231583f3e36476491dcb6f83277d981703525f438a988c422550ab53c38a4'
METHODS={'p3_1':('positive',65132,200),'p3_2':('positive',198772,200),
  'all_1':('all',65132,200),'select_1':('select',65132,130),
  'select_2':('select',198772,130),'relative_1':('relative',65132,130)}

def record(folder,key):
    path=ROOT/'models/choice'/folder/key
    r=path/'issued.json'
    a=json.loads(r.read_bytes())
    cfg=a['cfg']
    assert cfg['data']==CARD and cfg['source']==SOURCE and cfg['key']==key
    assert (cfg['mode'],cfg['seed'],cfg['epochs'])==METHODS[key]
    assert a['training_only'] and not a['test_outcomes']
    assert a['examples']==(620607 if cfg['mode']=='positive'else 658360)
    assert len(a['history'])==cfg['epochs'] and np.isfinite(np.array(a['history'])).all()
    assert sha(path/'final.pt')==a['final'] and sha(path/'latest.pt')==a['restart']
    assert ('epoch'+str(cfg['epochs'])+'.npz')in a['points']
    for f,s in a['points'].items():assert sha(path/f)==s
    return path,a,sha(r)

def scores(entry,d,mapping):
    key,(path,card,stamp)=entry
    q,index=mapping
    metrics={};late=[]
    for name in sorted(card['points']):
        f=path/name
        epoch=int(f.stem[5:])
        with np.load(f,allow_pickle=False)as p:
            x=p['values']
            np.testing.assert_array_equal(p['query'],q)
            assert x.shape[0]==1329 and x.shape[2]==2637 and np.isfinite(x).all()
        def take(k,prob=False):
            a=x[index,k,d.left].astype('d')
            b=x[index,k,d.right].astype('d')
            if prob:return expit(a)-expit(b)
            return a-b
        test={'binary':take(0)}
        if x.shape[1]>1:
            test['measured']=take(1+d.ep)
            test['quantitative']=take(3)
            test['relative']=.35*test['binary']+test['measured']+.4*test['quantitative']
        for k,u in test.items():
            metrics[f'{key}_{k}_{epoch}']=u
        if epoch==card['cfg']['epochs']:
            metrics[key+'_probability']=take(0,True)
        if epoch in (25,50,100,card['cfg']['epochs']):late.append(test)
    assert len(late)==4
    for k in late[0]:metrics[key+'_'+k+'_path']=np.mean([v[k]for v in late],axis=0)
    assert all(np.isfinite(y).all() and y.shape==d.label.shape for y in metrics.values())
    return metrics

def run(folder,destination,keys):
    dest=ROOT/'results/choice'/destination
    dest.mkdir(exist_ok=True,parents=True)
    pending=keys.split(',')
    assert len(set(pending))==len(pending)
    packets={k:record(folder,k)for k in pending}
    inputs={k:v[2]for k,v in packets.items()}
    d=load()
    z,q,lt,rt=axes(d)
    assert np.isin(d.ep,[0,1]).all()
    base=source_controls(d)
    baseline={k:base[k]for k in ('ordinary','BCP','BCP_exposure','PPB3','PPB4')}
    methods={}
    with ThreadPoolExecutor(max_workers=min(len(pending),6)) as pool:
        for packet in pool.map(lambda kv:scores(kv,d,(z['q'],q)),packets.items()):
            methods.update(packet)
    # Margins for individual source seeds and the primary two-seed control
    # are recorded separately. No downstream AIGIS score uses an official
    # PPB3 or PPB4 forecast as evidence.
    if 'p3_2'in pending:
        for name in ['binary_200','binary_path','probability']:
            methods['p3_bag_'+name]=.5*(methods['p3_1_'+name]+methods['p3_2_'+name])
        for name in ['relative_130','relative_path','measured_130']:
            methods['select_bag_'+name]=.5*(methods['select_1_'+name]+methods['select_2_'+name])
        for k in ('select_bag_relative_130','select_bag_relative_path','relative_1_relative_path',
                  'select_bag_measured_130','relative_1_relative_130'):
            for alpha in (.05,.16,.45):
                methods[f'combine_{k}_{alpha}']=d.margin_ordinary+alpha*methods[k]
        for gamma in (.06,.19,.50):
            methods[f'combined_typed_{gamma}']=d.margin_ordinary+gamma*(
                .45*methods['select_bag_relative_path']+.55*methods['relative_1_relative_path'])
    proposals={**baseline,**methods}
    save(dest/'predictions.npz',**methods)
    prelim=dict(code=sha(Path(__file__)),inputs=inputs,axis=STAMP,choices=DESC,forecast=sha(dest/'predictions.npz'),
       recipes={k:METHODS[k] for k in pending},primary='p3_1_binary_200')
    (dest/'issued.json').write_text(json.dumps(prelim,sort_keys=True,indent=1))
    checks=list(baseline)+['p3_1_binary_200']
    selected=[k for k in methods if k.endswith(('binary_200','binary_path','relative_130','relative_path','measured_130')) or
              k in ('p3_1_probability','p3_bag_probability','combined_typed_0.19')]
    rows=[dict(method=k,**dict(zip(KEYS,totals(d,v))))for k,v in proposals.items()]
    assert abs(rows[0]['choice']-.808551)<1.e-6
    byarm=[dict(arm=i,**x)for i in range(1,7)for x in view(d,proposals,d.doc==i)[0]]
    jobs=[(k,r)for k in selected for r in checks if k!=r]
    def paired(ki):
        k,r=ki
        return [dict(method=k,**t)for t in contrast(d,proposals[k],proposals[r],r)]
    with ThreadPoolExecutor(max_workers=9)as pool:
        comp=[v for block in pool.map(paired,jobs)for v in block]
    tables={}
    for name,data in [('summary',rows),('arms',byarm),('paired',comp)]:
        p=dest/(name+'.tsv')
        table(p,data);tables[name]=sha(p)
    print('PRIMARY',next(x for x in rows if x['method']=='p3_1_binary_200'),flush=True)
    for k in KEYS:print('SEARCH',k,max([r for r in rows if r['method']in methods],key=lambda r:r[k]))
    rec=dict(**prelim,tables=tables,issued=sha(dest/'issued.json'),tested=len(methods))
    (dest/'verified.json').write_text(json.dumps(rec,sort_keys=True,indent=1))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
