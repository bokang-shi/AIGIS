"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_context'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==12 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v12_22.py':doc['study']}
    seen=set()
    for item in idx['sources']:
        f=item['module'];need(f not in seen,f)
        p=HERE.parent/item['bundle']/'source'/f
        need(digest(p)==item['public_sha256'],f+' public digest')
        if f.endswith('.py'):compile(p.read_bytes(),f,'exec')
        if f in pins:need(pins[f]==item['research_sha256'],f+' original digest')
        seen.add(f)
    need(set(pins)<=seen,'Source closure')
    tables={}
    for f,proof in doc['outputs'].items():
        p=summary/f
        need(digest(p)==proof['sha256'],f)
        with p.open(encoding='utf8',newline='')as h:rows=list(csv.DictReader(h,delimiter='\t'))
        need(len(rows)==proof['rows'],f+' row count')
        tables[p.stem]=rows
    need(len(tables['learners'])==192 and len(tables['forecasts'])==24,'Fits')
    need(len(tables['priors'])==12 and len(tables['orders'])==1200,'Forecasts')
    need(len(tables['slices'])==96 and len(tables['proposals'])==9,'Auxiliary evidence')
    views={}
    for r in tables['forecasts']:
        need(r['test_labels']=='0' and r['header']==doc['arms'][r['model']]['scores'][r['role']],'Role record')
        key=(doc['arms'][r['model']]['parameters']['mode'],r['role'])
        value=tuple(r[k]for k in ['train','held','frozen_panel','receptors'])
        if key not in views:views[key]=value
        need(views[key]==value,'Matched input')
    focus={}
    for r in tables['orders']:
        item=doc['studies'][r['study']]
        ref=item['prior']
        need(r['model']==item['model']and r['n']=='21856'and r['positive']=='18164','Matched total')
        equal(float(r['map10'])-ref['map10'],r['map_delta'])
        equal(float(r['map10'])-item['original']['map10'],r['phase20_delta'])
        need(float(r['map_lo'])<=float(r['map_delta'])<=float(r['map_hi']),'Interval')
        for k in ('a1','w1','a3','w3','a10','w10'):
            need(int(r[k])-ref[k]==int(r[k+'_net'])==int(r[k+'_added'])-int(r[k+'_removed']),'Net counts')
        if r['focus']=='True':
            need(item['rule']==r['policy'],'Common rule')
            need(r['entered']==r['switched']==r['a10_net']==r['w10_net']=='0','Frozen set')
            focus[r['study']]=r
    need(len(focus)==12,'Policy accounting')
    equal(focus['top03']['map10'],.7795250941)
    equal(focus['ctrlF']['map10'],.8245255680)
    for target in ('top03','ctrlF'):
        need(all(float(focus[target]['role'+str(k)])>0 for k in range(4)),'Positive direction in four roles')
    print('Verified',len(seen),'sources and',sum(map(len,tables.values())),'rows')
if __name__=='__main__':main()
