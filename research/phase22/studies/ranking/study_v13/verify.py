"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_full'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==13 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v13_22.py':doc['study']}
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
    clocks=set(doc['clocks'])
    need({'first','series'} <= clocks <= {'first','series','ordinary'},'Clock registry')
    need(len(tables['forecast'])==4*len(clocks),'Forecast count')
    headers={}
    for r in tables['forecast']:
        key=(r['clock'],r['method'])
        need(key not in headers and all(len(r[k])==64 for k in ['manifest','forecast','design','prediction']),'Registered forecast')
        headers[key]=r
    if 'ordinary' in clocks:
        for arm in ('full','restricted','contacts','chemistry'):
            need(headers['series',arm]['prediction']==headers['ordinary',arm]['prediction'],'Shared exact assay predictions')
    records={}
    for r in tables['policy']:
        key=(r['clock'],r['scope'],r['method'])
        need(key not in records,'Repeated score')
        records[key]=r
        need(0.<=float(r['macro'])<=1. and 0.<=float(r['pairwise'])<=1.,'Score bounds')
        need(int(r['queries'])<=int(r['pairs']) and 0<=int(r['ties'])<=int(r['pairs']),'Coverage')
        if r['scope']=='all':
            need((int(r['queries']),int(r['pairs']))==((2664,4777) if r['clock']=='first' else (6119,10753)),'Full incidence')
    for r in tables['comparison']:
        clock,scope=r['clock'],r['scope']
        a=records[clock,scope,r['reference']];b=records[clock,scope,r['method']]
        need(a['queries']==b['queries']==r['queries'] and a['pairs']==b['pairs']==r['pairs'],'Matched addresses')
        equal(float(r['first']),float(a['macro']))
        equal(float(r['second']),float(b['macro']))
        equal(float(r['delta']),float(r['second'])-float(r['first']))
        equal(float(r['delta']),float(r['net'])/int(r['queries']))
        need(int(r['up'])+int(r['down'])<=int(r['queries']),'Paired direction')
        if r['lo'] not in ('','NA'):need(float(r['lo'])<=float(r['delta'])<=float(r['hi']),'Interval')
    for clock in clocks:
        for method in ['ind_old','ind_opposed','full_coverage','restricted_coverage','ind_safe']:
            allrow=records[clock,'all',method]
            hits=[records[clock,scope,method]for scope in ('ind_both','ind_neither')]
            for k in ['queries','pairs']:need(sum(int(r[k])for r in hits)==int(allrow[k]),'Coverage partition')
            equal(sum(float(r['macro'])*int(r['queries'])for r in hits)/int(allrow['queries']),float(allrow['macro']))
    gates={}
    for row in tables['preference']:
        key=(row['year'],row['scope'],row['method'])
        need(key not in gates,'Duplicate preference')
        need(0<=float(row['mean'])<=1 and 0<int(row['queries'])<=int(row['pairs']),'Preference range')
        gates[key]=row
    for k,entry in doc['catalogues'].items():
        total=2664 if k=='2023' else 6119
        need(entry['reference']['cut']==int(k)-1 and len(entry['certificate'])==64,'Historical cutoff')
        cov=[r for r in tables['nomination']if r['year']==k]
        for method in ['ind','joint','panel']:
            small=[r for r in cov if r['method']==method]
            need(len(small)==4 and sum(int(r['pairs'])for r in small)==int(gates[k,'all','broad']['pairs']),'Complete nomination states')
            equal(sum(float(r['total_credit'])for r in small),float(gates[k,'all','broad']['mean']))
        equal(float(gates[k,'all','broad']['mean']),float(records['first'if k=='2023'else'series','all','full_broad']['macro']))
        for arm in ['catalogue','ind','panel','joint']:
            item=next(v for v in tables['retrieval']if v['year']==k and v['method']==arm+'_full_broad')
            equal(float(item['choice']),float(gates[k,'all',arm+'_full_broad_ten']['mean']))
            need(int(item['mixed'])==total,'Censored coverage')
    for r in tables['gate_delta']:
        a=gates[r['year'],r['scope'],r['reference']]
        b=gates[r['year'],r['scope'],r['method']]
        equal(float(a['mean']),float(r['first']))
        equal(float(b['mean']),float(r['second']))
        need(r['n']==a['queries']==b['queries'],'Identical mixed denominator')
        equal(float(r['delta']),float(r['second'])-float(r['first']))
        if r['boot_draws'] not in ('','NA'):
            need(int(r['boot_draws'])==8192 and float(r['boot_lower'])<=float(r['boot_upper']),'Bootstrap bounds')
    print('Verified',len(seen),'sources,',len(records),'policies,',len(tables['comparison']),'matched differences')
if __name__=='__main__':main()
