"""Pairwise development analysis after verifying the exact target search receipts."""
from probe_later22 import *
from receptor_evaluation22 import contrast,PINS_EXACT
def exact(key):
    name,signature=PINS_EXACT[key]
    parent=ARCHIVE/('multiyear_'+name)
    m=file(check(parent/'forecast.json',signature))
    committee=m['inputs'];assert committee['parameters']['policy']==key
    check(HERE/'receptor_signature22.py',committee['program'])
    for tag,h in committee['evidence'].items():check(HERE/tag,h)
    root=parent/'2024'
    row=file(check(root/'measure.json',m['studies']['2024_measure']))
    settings=file(check(root/'study.json',row['design']))
    assert settings['settings']==committee and settings['estimate']==2024 and settings['cut']==2023 and settings['query_signs']==0
    data=read(check(root/'measure.npz',row['output']))
    for k,h in row['fields'].items():assert sig(data[k])==h
    notes=dict(reference=signature,source=m['studies']['2024_measure'],receipt=row['design'],file=row['output'],
         job=committee['job'],release=committee['release'],mask=committee['mask'],fields=row['fields'])
    return data,notes
def render(tag,left,right):
    packets={};sources={}
    for method in PINS_EXACT:packets[method],sources[method]=exact(method)
    initial={};first={}
    for label,name in [('ind',left),('joint',right)]:initial[label],first[name]=predictions(name)
    key,table,weights=scorers()
    z=roster();q=np.flatnonzero(z['safe']);axis=z['eligible']
    for x in [*packets.values(),*initial.values()]:
        eq(q[x['rows']].astype('i8')*P+axis[x['target']],key)
    labels=read(check(EARLY/'bank_later.npz',OBS),'pos','neg','fold','groups','sim')
    y=np.isin(key,labels['pos']).astype('i1')-np.isin(key,labels['neg']).astype('i1')
    assert np.abs(y).min()==1
    groups=dict(chemistry=labels['groups'][q],library=labels['fold'][q])
    sim=labels['sim'][q]
    ranges=dict(low=sim<.5,distant=sim<.4,near=sim>=.6,outside=~np.isin(groups['chemistry'],[2,7,27,78]))
    ranges.update({f'role{k}':groups['library']==k for k in range(4)})
    result=contrast(packets,initial,y,groups,ranges,table)
    assert result['all']['queries']==6119 and result['all']['pairs']==10753
    for label in ['all','ind_both','ind_neither','outside','distant']:
        log(label,result[label]['queries'],*[round(result[label]['scores'][key]['mean'],7)for key in
          ('molecular','ind_previous','full_coverage','full_molecular','chemistry_molecular','joint_dual')])
    header=dict(code={k:sha(HERE/k)for k in ['receptor_later22.py','probe_later22.py','contest_metrics_late22.py',
            'receptor_evaluation22.py','receptor_signature22.py']},expert=weights,address=sig(key),
            references=first,forecast=sources,labels=OBS,statistics=result)
    p=SUITE/(tag+'.json.gz')
    atomic(p,lambda stream:stream.write(gzip.compress(json.dumps(header,default=simple,sort_keys=True,allow_nan=False).encode(),mtime=0)))
    log('written',p.name,sha(p))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('left');p.add_argument('right')
    cfg=p.parse_args();render(cfg.tag,cfg.left,cfg.right)
