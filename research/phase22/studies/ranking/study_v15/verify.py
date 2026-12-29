"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_coactive'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==15 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v15_22.py':doc['study']}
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
    need(doc['version']==15 and doc['tests']==dict(small_cases=21,enumerated=6524,direct=100,seed=8215),'Executable checks')
    import runpy
    reference=runpy.run_path(str(HERE/'source/portable/ap_order22.py'))
    need(reference['validate']()==doc['reference_tests'],'Scalar reference enumeration')
    need(not doc['v14']['labels']and doc['newer']==doc['v14']['packet'],'No outcome payload')
    need(len(tables['fit'])==32 and len(tables['reference'])==6,'Fit and reference count')
    for rows in tables.values():need(all(all(z.strip()for z in r.values())for r in rows),'Explicit missing values')
    for r in tables['fit']:
        need(int(r['training_queries'])>int(r['multiple'])>0 and 0<int(r['coactive'])<=int(r['conditional_events'])*31,'Conditional fit support')
        need(all(len(r[k])==64 for k in ('weight','model','registration','forecast')),'Conditioning proof')
    scores={}
    for r in tables['reference']:
        need((int(r['n']),int(r['positive']),int(r['mixed']))==(18323,14631,6119),'Cohort identity')
        need(int(r['covered'])==(6879 if r['branch']=='ind'else 7467),'Complete menus')
        scores[r['branch'],r['profile']]=r
    for r in tables['policy']:
        key=(r['branch'],r['id']);need(key not in scores,'Policy uniqueness')
        scores[key]=r
        base=scores[r['branch'],'v12']
        need(int(r['leaders'])==0 and r['a1']==base['a1']and r['w1']==base['w1'],'Protected leaders')
        need(float(r['model_advantage'])>=-1.e-8 and len(r['model_forecast'])==64,'Optimizer feasibility')
        equal(r['ap_delta'],float(r['map10'])-float(base['map10']))
        equal(r['pref_delta'],float(r['choice'])-float(base['choice']))
        equal(r['all_map10'],doc['anchor'][r['branch']]+float(r['ap_net'])/18164.)
        for m in ('a3','w3','a10','w10'):need(int(r['delta_'+m])==int(r[m])-int(base[m]),'Signed count')
    for p in tables['comparison']:
        a=scores[p['branch'],p['control']];b=scores[p['branch'],p['alternative']]
        equal(float(p['second'])-float(p['first']),p['delta'])
        if p['scope']=='all':
            need(int(p['n'])==14631,'Eligible query count')
            equal(a['map10'],p['first']);equal(b['map10'],p['second'])
            if p['bootstrap_effect']!='NA':
                equal(p['delta'],p['bootstrap_effect'])
                need(float(p['bootstrap_low'])<=float(p['bootstrap_high']),'Bootstrap order')
            for m in ('a3','w3','a10','w10'):equal(p[m],float(b[m])-float(a[m]))
    for r in tables['selection']:
        above=scores[r['branch'],r['policy']]
        prior=scores[r['branch'],r['profile']]
        equal(r['all_map10'],above['all_map10'])
        for key in ('map10','choice','recall10'):equal(float(above[key])-float(prior[key]),r[key+'_effect'])
    print('Verified',len(seen),'sources,',len(tables['fit']),'fits,',len(tables['policy']),'policies and',len(tables['comparison']),'paired comparisons')
if __name__=='__main__':main()
