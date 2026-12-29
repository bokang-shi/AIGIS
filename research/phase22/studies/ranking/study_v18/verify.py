"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_portable'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==18 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15),('survey_index', 16),('fusion_index', 17)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v18_22.py':doc['study']}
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
    import runpy
    public=runpy.run_path(str(HERE/'source/portable/rank_comparison22.py'))
    need(public['validate'](),'Measurement self-test')
    lock=doc['freeze']
    need(lock['selection']==[0,1]and lock['evaluation']==[2,3],'Locked roles')
    need(len(tables['checks'])==12 and len(tables['headline'])==21,'Complete native inventory')
    for rows in tables.values():need(all(all(v.strip()for v in r.values())for r in rows),'Missing marker')
    each={}
    for r in tables['headline']:
        role=r['roles'];name=r['route']
        each[role,name]=r
        need(lock['recipes'][name]==r['recipe'],'Recipe')
        equal(float(r['after_map10'])-float(r['before_map10']),r['delta'])
        need(int(r['resample_draws'])==4096 and int(r['resample_flips'])==32768,'Resampling')
        need(0<=float(r['resample_p'])<=float(r['holm'])<=1,'Adjusted values')
        for k in ('a1','w1','a10','w10')+(('a3','w3')if name!='independent'else()):
            equal(r['before_'+k],r['after_'+k])
        if role=='0123':need((int(r['n']),int(r['positive']),int(r['mixed']))==(18323,14631,6119),'Eligible later roster')
    need(sum(int(r['positions'])for r in tables['checks'])==549690,'Complete public API position count')
    for r in tables['checks']:
        need(r['replayed']=='True','Complete API replay')
        record=each[r['roles'],r['route']]
        need(r['weights']==lock['packages'] and len(r['registration'])==64,'Weights and graph')
        need(r['order']==record['new'],'Forecast')
        if r['replayed']=='True':need(int(r['positions'])==10*int(record['n'])and len(r['receipt'])==64,'Replay count')
    for name in lock['recipes']:
        for role in ('01','23','0123'):
            for key in ('n','positive','mixed','moved'):need(int(each[role,name][key])==sum(int(each[k,name][key])for k in role),'Combined support')
            for item in ('before_','after_'):
                for metric,count in [('map10','positive'),('choice','mixed')]:
                    estimate=sum(float(each[r,name][item+metric])*int(each[r,name][count])for r in role)/int(each[role,name][count])
                    equal(estimate,each[role,name][item+metric])
    for r in tables['curves']:
        equal(float(r['second'])-float(r['first']),r['delta'])
        equal(float(r['gain'])-float(r['loss']),r['net'])
        if r['subgroup']=='all'and r['metric']=='ap'and r['rank']=='10':
            equal(r['delta'],each[r['roles'],r['route']]['delta'])
    print('Verified',len(seen),'sources,',len(each),'routes and',len(tables['curves']),'paired changes')
if __name__=='__main__':main()
