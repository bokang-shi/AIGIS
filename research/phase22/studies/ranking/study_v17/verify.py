"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_static'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==17 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15),('survey_index', 16)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v17_22.py':doc['study']}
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
    for rows in tables.values():need(all(all(v.strip()for v in r.values())for r in rows),'Explicit missing markers')
    need(len(tables['networks'])==12 and len(tables['earlier'])==32,'Calendar fits')
    configurations={r['name']:r for r in tables['networks']}
    for name,r in configurations.items():
        need(int(r['clock'])in (2022,2023)and int(r['epochs'])==12,'Fit clock')
        need(all(len(r[k])==64 for k in ('model','header','stored','receipt','dense','profile_source','profile_order')),'Signed model or all-target output')
        need(doc['settings'][name]['last']==int(r['clock']),'Model protocol')
    for a,b in [('calendar','swap'),('calendar','off'),('network','network_off'),('network','network_shuffle'),('private','network'),('network_held','private_held')]:
        for k in ('clock','layers','seed','batch','lr','epochs','power','steps'):need(configurations[a][k]==configurations[b][k],'Unmatched '+k)
    for r in tables['earlier']:need(configurations[r['name']]['clock']=='2022','First reports must be omitted')
    levels={};assay={}
    for r in tables['retrieval']:
        need((int(r['n']),int(r['positive']),int(r['mixed']))==(18323,14631,6119),'Cohort')
        levels[r['name'],r['method']]=r
    for r in tables['preference']:
        need(int(r['pairs'])==10753 and int(r['mixed'])==6119,'Pair denominator')
        assay[r['name'],r['head']]=r
    need(len(levels)==len(assay)==96,'Raw heads')
    for r in tables['matched']:
        equal(float(r['second'])-float(r['first']),r['delta'])
        if r['resample_effect']!='NA':equal(r['delta'],r['resample_effect'])
        if r['subset']!='all':continue
        control=levels if r['experiment']=='retrieval'else assay
        for key in ('first','second'):
            m=r['metric']
            x=float(control[r[key+'_rule'],r['head']][m])
            if m.startswith(('w','a')):x/=int(r['n'])
            need(abs(x-float(r[key]))<1.e-7,'Level mismatch')
    anchor={r['name']:r for r in tables['fixed_order']}
    for r in anchor.values():
        a=anchor[r['reference']]
        for k in ('a1','w1','a3','w3','a10','w10','hit1','recall10'):need(a[k]==r[k],'Protected prefix and membership')
    print('Verified',len(seen),'sources, 12 fitted networks with',len(tables['matched']),'paired comparisons')
if __name__=='__main__':main()
