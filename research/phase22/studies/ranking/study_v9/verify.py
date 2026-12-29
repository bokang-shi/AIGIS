"""Dependency-free verification of the aggregate evidence and source chain."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(value,label):
    if not value:raise ValueError(label)
def equal(a,b):need(abs(float(a)-float(b))<3.e-9,str((a,b)))
def main():
    index=json.loads((HERE/'index.json').read_bytes())
    evidence=HERE.parents[2]/'evidence/ranking_history'
    need(index['version']==9 and digest(evidence/'evidence.json')==index['evidence'],'Evidence index')
    doc=json.loads((evidence/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(not doc['earlier_changes']and doc['occupied']==1322,'Development coverage')
    need(doc['role_heads']['shape']==[18323,2,10,11]and sum(doc['overlap'].values())==46914,'Score aperture')
    for k,bundle in [('shared_index','study_v7'),('legacy_index','study_v8')]:
        need(digest(HERE.parent/bundle/'index.json')==index[k],k)
    pins={**doc['source'],'evidence_v9_22.py':doc['study']}
    found=set()
    for f in index['sources']:
        name=f['module'];need(name not in found,name+' repeated')
        path=HERE.parent/f['bundle']/'source'/name
        need(digest(path)==f['public_sha256'],name)
        compile(path.read_text(encoding='utf8'),name,'exec')
        if name in pins:need(pins[name]==f['research_sha256'],name+' provenance')
        found.add(name)
    need(set(pins)<=found,'Source closure')
    tables={}
    for name,spec in doc['outputs'].items():
        p=evidence/name
        need(digest(p)==spec['sha256'],name)
        with p.open(encoding='utf8',newline='')as f:rows=list(csv.DictReader(f,delimiter='\t'))
        need(len(rows)==spec['rows'],name+' rows')
        tables[p.stem]=rows
    rows=tables['history']
    need(len(rows)==5 and len({v['train_sha256']for v in rows if v['model']in ('common','chemical','reassigned')})==1,'Graph controls')
    for name,ref in [('aligned','common'),('matched','matched')]:
        for group,size in [('all',6119),('novel',1667)]:
            selected={x['method']:x for x in tables[name]if x['subset']==group}
            baseline=selected[ref]
            need(int(baseline['molecules'])==size,'Subset size')
            for method,d in selected.items():equal(float(baseline['mean'])-float(d['mean']),d[ref+'_minus_delta'])
            print(name,group,ref,baseline['mean'])
    need(len(tables['matched_fits'])==12,'Crossed-expert fit count')
    for mode in ('ind','joint'):
        both=[r for r in tables['decisions']if r['mode']==mode and r['subset']=='mixed']
        need(len(both)==225 and all(int(r['opposed'])==6119 and int(r['comparisons'])==10753 for r in both),'Mixed slate')
        for criterion in ('within','mixed','overall'):
            field='concordance'if criterion=='within'else'auroc'
            trial=[r for r in tables['selection']if r['mode']==mode and r['criterion']==criterion]
            need(len(trial)==5 and {int(r['excluded_role'])for r in trial}==set(range(-1,4)),'Operator selection')
            all_=next(r for r in trial if r['excluded_role']=='-1')
            measures={r['method']:r for r in tables['comparisons']if r['mode']==mode and r['subset']==criterion+'_selected'}
            terms={r['method']:r for r in tables['decisions']if r['mode']==mode and r['subset']==('overall'if criterion=='overall'else'mixed')}
            equal(measures['current'][field],terms[all_['current']][field])
            for r in measures.values():
                equal(float(measures['current']['auroc'])-float(r['auroc']),r['reference_roc_minus_delta'])
                equal(float(measures['current']['concordance'])-float(r['concordance']),r['reference_within_minus_delta'])
            print(mode,criterion,measures['previous'][field],'to',measures['current'][field])
        choices=[r for r in tables['reranking']if r['mode']==mode]
        need(len(choices)==182,'Order alternatives')
        for row in choices:
            need(row['net_a10']==row['net_w10']=='0','Unexpected change in membership')
            equal(float(row['map10'])-doc['start'][mode]['map10'],row['map10_delta'])
    print('Verified',len(found),'source modules and',len(tables),'aggregate tables')
if __name__=='__main__':main()
