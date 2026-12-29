"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_risk'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==19 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15),('survey_index', 16),('fusion_index', 17),('native_index', 18)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v19_22.py':doc['study']}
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
    need(doc['calibration']['labels']==False,'Label-free actions')
    need(doc['calibration']['groups']==1322 and doc['calibration']['mode']==['ind','joint'],'Strata')
    need(doc['calibration']['packet']=='1f5f819360b23e76fedc0bd4a6488ae578e97233c4d361683be7948deb3bd668','Issued addresses')
    need(doc['prior_issue']=='91d140305b4dc32bbbf515221e0e6d2af34505decfdf1e9e77aa3a3f13eaabe1','Prior receipt')
    for rows in tables.values():need(all(all(v.strip()for v in r.values())for r in rows),'Missing marker')
    studies=tables['partitions']
    need(len(studies)==40 and len(set(q['key']for q in studies))==40,'All held calibrations')
    need(len(tables['fits'])==3,'Upstream fits')
    for r in tables['fits']:
        need(int(r['molecules'])==934782 and int(r['records'])==1913005 and int(r['unsigned'])==59523,'Historical inputs')
        need(doc['calibration']['inputs'][r['expert']]==r['receipt'],'Panel digest')
    for m in range(2):
        panel=[r for r in studies if int(r['key'][1])==m]
        need(sum(int(v['nheld'])for v in panel)==18323,'Eligible roster')
        need(sum(int(v['excluded'])for v in panel)==1322,'Chemical roster')
        for k in range(4):
            part=[r for r in panel if int(r['key'][3])==k]
            need(len(part)==5,'Five partitions')
            n=sum(int(r['nheld'])for r in part)
            for r in part:
                need(int(r['nheld'])+int(r['nfit'])==n,'Role containment')
                need(int(r['duplicate_owners'])==int(r['group_overlap'])==0,'No shared owners')
    orders={}
    for r in tables['orders']:
        key=(r['arm'],r['study'],r['rule'])
        need(key not in orders,'Repeated route')
        orders[key]=r
        for k in ('a1','w1','a10','w10','recall10'):equal(r['before_'+k],r['after_'+k])
    need(len(orders)==60 and len(tables['effects'])==240,'Complete comparisons')
    for r in tables['effects']:
        k=r['metric']
        z=orders[r['arm'],r['study'],r['rule']]
        equal(float(r['gained'])-float(r['lost']),r['net'])
        equal(sum(float(r['role'+str(k)])for k in range(4)),r['net'])
        d=float(z['after_'+k])-float(z['before_'+k])
        if k in ('a3','w3'):equal(d,r['net'])
        else:equal(d,r['delta'])
        need(abs(float(r['delta'])*int(r['n'])-float(r['net']))<.000002,'Denominator check')
    print('Verified',len(seen),'sources,',len(studies),'calibrations and',len(tables['effects']),'paired changes')
if __name__=='__main__':main()
