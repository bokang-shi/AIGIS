"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_year'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==11 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v11_22.py':doc['study']}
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
    need(len(tables['learners'])==40 and len(doc['arms'])==10,'Fits')
    for row in tables['learners']:
        need(row['proof']==doc['arms'][row['arm']]['models'][row['task']],'Weights')
    for section in ('calendar','subsequent'):
        for row in tables[section]:
            d=float(row['second'])-float(row['first'])
            need(abs(d-float(row['delta']))<4.e-7,'Means')
            need(float(row['lo'])<=float(row['delta'])<=float(row['hi']),'Intervals')
            lost=row['lost'if section=='calendar'else 'forfeited']
            need(abs(float(row['net'])-float(row['gained'])+float(lost))<.02,'Changes')
    hold=next(r for r in tables['calendar']if r['order']=='duel'and r['stratum']=='all'and r['metric']=='map10'and r['unit']=='document')
    need(hold['n']=='25379'and hold['groups']=='473','Held coverage')
    equal(hold['delta'],.014146014932147165)
    after=next(r for r in tables['subsequent']if r['contrast']=='historicalAB'and r['order']=='duel'and r['stratum']=='all'and r['metric']=='map10')
    need(after['n']=='14631','Later coverage')
    equal(after['delta'],.0238986435)
    print('Passed',len(seen),'sources and',sum(map(len,tables.values())),'rows')
if __name__=='__main__':main()
