"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_calendar'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==16 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v16_22.py':doc['study']}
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
    need(len(tables['fits'])==28 and len(tables['schedule'])==44,'Registered model counts')
    need(len(tables['source'])==6 and len(tables['ranking'])==360,'All retrieval policies')
    need(doc['eligibility']['Guard']['blocked_frameworks']==13646,'Exclusion inventory')
    for item in tables.values():need(all(all(v.strip()for v in row.values())for row in item),'Explicit missing markers')
    for row in tables['schedule']:need(int(row['last'])<int(row['period'])<=2022,'Earlier donors')
    for row in tables['source']:
        need(int(row['learning_through'])==(int(row['year'])-1 if row['study']=='Surface'else 2022),'Training clock')
        need(row['donor_exposures']in ('NA','0'),'No target exposures')
    levels={}
    for r in tables['ranking']:
        y=int(r['year'])
        need(tuple(int(r[k])for k in ('n','positive','mixed'))==((32666,25379,2664)if y==2023 else(18323,14631,6119)),'Cohort')
        need(len(r['order'])==64 and r['source']in ('ind','joint'),'Issued slate')
        if r['scores']!='NA':need(int(r['unrestricted_pairs'])==(4777 if y==2023 else 10753),'Opposing pairs')
        levels[y,r['study'],r['rule']]=r
    for r in tables['contrasts']:
        equal(float(r['second'])-float(r['first']),r['delta'])
        if r['resample_effect']!='NA':equal(r['delta'],r['resample_effect'])
        if r['subset']!='all':continue
        mode=r['policy'];y=int(r['year'])
        for side,special in (('first','Dated'),('second','Guard')):
            control=special if mode=='blocked'else mode
            source=levels[y,control,r[side+'_rule']]
            metric=r['metric']
            if metric in ('w10','a10'):need(abs(float(r[side])*int(r['n'])-float(source[metric]))<.00002,'Count effect')
            elif metric=='uncensored':equal(r[side],source['unrestricted_macro'])
            elif metric=='hit1':need(abs(float(r[side])-float(source[metric]))<1.e-7,'Hit@1 float precision')
            else:equal(r[side],source[metric])
    print('Verified',len(seen),'sources,',len(levels),'score rows and',len(tables['contrasts']),'paired cluster contrasts')
if __name__=='__main__':main()
