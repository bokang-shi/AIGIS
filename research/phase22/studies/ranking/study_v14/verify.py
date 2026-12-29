"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_lists'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==14 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v14_22.py':doc['study']}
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
    def registered(r):
        return (r['run'],r['arm'],r['policy'])
    def check_score(r,clock):
        expected=(32666,25379,2664)if clock=='2023'else (18323,14631,6119)
        need(tuple(int(r[k])for k in ('n','positive','mixed'))==expected,'Roster size')
        need(all(0.<=float(r[k])<=1. for k in ('hit1','hit10','recall10','choice','map10')),'Rate bounds')
        for signal in ('a','w'):
            one,three,ten=[int(r[signal+str(i)])for i in (1,3,10)]
            need(0<=one<=three<=ten<=expected[0]*10,'Top-K nesting')
        need(len(r['order'])==64,'Forecast digest')
    need(doc['version']==14 and len(doc['calendar'])==3,'Calendar packets')
    need(len(doc['reports'])==4 and len(doc['baseline'])==64,'Development panels')
    for rows in tables.values():
        need(all(all(str(v).strip()for v in r.values())for r in rows),'Explicit missing values')
    clocks={}
    for r in tables['clock_arm']:
        need(int(r['last'])<int(r['year'])and int(r['last'])>=2022,'Training horizon')
        need(all(len(r[k])==64 for k in ('scores','manifest','plan')),'Model registration')
    for r in tables['clock_slate']:
        check_score(r,r['year'])
        key=(r['run'],r['year'],r['arm']);need(key not in clocks,'Prediction key')
        clocks[key]=r
    for r in tables['clock_contrast']:
        key=(r['run'],r['year'])
        a=clocks[key+(r['base'],)];b=clocks[key+(r['alternative'],)]
        equal(r['delta'],float(r['second'])-float(r['first']))
        need(0<int(r['groups'])<=int(r['n'])<=int(a['positive']),'Matched positive group support')
        if r['scope']=='all':
            equal(r['first'],a['map10']);equal(r['second'],b['map10'])
            equal(r['choice'],float(b['choice'])-float(a['choice']))
            for k in ('a1','w1','a3','w3','a10','w10'):
                equal(float(r[k]),int(b[k])-int(a[k]))
        if r['draws']!='NA':
            need(int(r['draws'])==4096 and float(r['boot_low'])<=float(r['boot_high']),'Calendar bounds')
    records={}
    for r in tables['policy']:
        check_score(r,'2024')
        key=registered(r);need(key not in records,'Unique experiment label')
        records[key]=r
        baseline=doc['reports'][r['run']]['arms'][r['arm']]['assays']
        equal(r['ap_delta'],float(r['map10'])-baseline['map10'])
        equal(r['pref_delta'],float(r['choice'])-baseline['choice'])
        equal(r['all_map10'],doc['reference'][r['arm']]+float(r['ap_net'])/18164.)
        for k in ('a1','w1','a3','w3','a10','w10'):
            need(int(r['delta_'+k])==int(r[k])-baseline[k],'Count differences')
        if r['policy']=='initial':need(int(r['changed'])==0,'Control invariance')
    for run,s in doc['reports'].items():
        for arm,h in s['arms'].items():
            keys=[k for k in records if k[:2]==(run,arm)]
            need(len(keys)==h['tests'],'Policy count')
            need(len({records[k]['order']for k in keys})==h['distinct'],'Distinct order count')
    for r in tables['selection']:
        origin=records[registered(r)]
        need(r['order']==origin['order'],'Selected order')
        equal(r['all_map10'],origin['all_map10'])
        equal(r['map10_effect'],origin['ap_delta'])
        equal(r['choice_effect'],origin['pref_delta'])
        for key in ('map10','choice','recall10'):
            need(float(r[key+'_low'])<=float(r[key+'_high']),'Bootstrap bounds')
    print('Verified',len(seen),'sources,',len(clocks),'historical slates and',len(records),'policy rows')
if __name__=='__main__':main()
