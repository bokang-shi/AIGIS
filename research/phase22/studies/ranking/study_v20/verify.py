"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_receptors'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==20 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15),('survey_index', 16),('fusion_index', 17),('native_index', 18),('risk_index', 19)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v20_22.py':doc['study']}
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
    for rows in tables.values():need(all(all(v.strip()for v in r.values())for r in rows),'Missing marker')
    a=doc['strict'];b=doc['expanded']
    need(a['epoch']==12 and b['epoch']==19 and a['configuration']['name']=='strict','Specialists')
    need(a['record']['identities']==52614 and a['record']['pairs']==618822,'Prior fit')
    need(a['screen']['excluded_identities']==13 and a['screen']['removed']==247,'Prior screen')
    need(b['record']['n']==934782 and b['record']['records']==1913005,'Expanded bank')
    need(b['screen']['any']==0 and b['screen']['size']==1119925,'No shared identities')
    need(doc['exposures']['broad']['historical']==1160212,'Scaffold screen')
    for label,field in [('contrasts','value'),('receptors','macro'),('reversals','mean'),('selectivity','mean'),('scaffolds','strict')]:
        for r in tables[label]:
            y='model'if label=='scaffolds'else'primary'
            equal(float(r[y])-float(r[field]),r['delta'])
            need(0<=float(r[field])<=1 and 0<=float(r[y])<=1,'Probabilities')
            need(float(r['lo'])<=float(r['delta'])<=float(r['hi']),'Paired interval')
    def row(k,p):
        a=[r for r in tables[k]if r['model']=='pair_strict'and r['panel']==p]
        need(len(a)==1,(k,p))
        return a[0]
    origin={r['model']:r for r in tables['training']}
    for arm,comp in [('common','chemical'),('common','reassigned'),('documented','documented_chemical')]:
        need(all(origin[arm][k]==origin[comp][k]for k in ('seed','train','assay','lr','epochs')),'Control training')
    for k,n,m in [('minimum_1',311,864982),('minimum_3',98,692006)]:
        r=row('receptors',k)
        need(int(r['receptors'])==n and int(r['pairs'])==m,'Receptor axis')
        if k=='minimum_3':need(float(r['chem_lo'])>0 and float(r['chem_hi'])>0,'Chemical deletion')
    for k,n,m in [('all_1_either',120,132911),('all_1_across',65,111538)]:
        r=row('reversals',k)
        need(int(r['pairs'])==n and int(r['comparisons'])==m,'Reversal axis')
        need(float(r['remove_min'])>0,'Omit one receptor')
    for r in tables['scaffolds']:
        if r['screen']=='broad_whole':
            need(int(r['roster'])==10372 and int(r['groups'])==766,'Whole-group roster')
    a=row('selectivity','all')
    need(a['n']=='6119'and a['pairs']=='10753','Within-query axis')
    need(float(a['lo'])<0<float(a['hi']),'Uncertain within-query contrast')
    print('Verified conditional sign, reversal, mixed-query and scaffold panels')
if __name__=='__main__':main()
