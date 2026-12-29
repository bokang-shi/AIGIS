"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_sign_controls'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==22 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15),('survey_index', 16),('fusion_index', 17),('native_index', 18),('risk_index', 19),('specificity_index', 20),('distance_index', 21)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v22_22.py':doc['study']}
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
    need(doc['prior']=='c9b858df6b1a98f089b9db251f884f3036803347b5f3ea54c3537870ee72f71b','Prior receipt')
    lock=doc['lock']
    need(lock['final_epoch']==15 and not lock['labels_in_inference']and lock['seed']==151298,'Locked settings')
    fits={r['model']:r for r in tables['fits']}
    for k,v in zip(lock['architectures'],['full','reassigned','off']):
        r=fits[k]
        need(r['assignment']==v and r['epochs']=='15'and r['seed']=='151298','Comparators')
        need(r['weights']==doc['entry'][k]['weights'],'Checkpoint digest')
        need(r['molecules']=='934782'and r['examples']=='1913005'and r['unsigned']=='59523','Exposures')
    need(len(set(r['trace']for r in fits.values()))==1,'Common training rows')
    ref={(r['subset']):r for r in tables['measure']if r['method']==doc['reference']}
    need(int(ref['all']['n'])==6119 and int(ref['all']['pairs'])==10753,'Mixed cohort')
    for r in tables['measure']:equal(float(ref[r['subset']]['mean'])-float(r['mean']),r['delta'])
    for label,key in [('receptors','macro'),('direction','mean')]:
        for r in tables[label]:equal(float(r['primary'])-float(r[key]),r['delta'])
    for r in tables['transfer']:equal(float(r['after'])-float(r['before']),r['delta'])
    for r in tables['standalone']:need(r['n']=='18323'and r['positive']=='14631','Standalone roster')
    for k,v in [('minimum_1',311),('minimum_3',98)]:
        values=[r for r in tables['receptors']if r['panel']==k]
        need(len(values)==14 and all(int(r['receptors'])==v for r in values),'Fixed receptor count')
    for k,v in [('all_1_either',120),('all_1_across',65)]:
        values=[r for r in tables['direction']if r['panel']==k]
        need(len(values)==18 and all(int(r['pairs'])==v for r in values),'Reversal count')
    print('Verified matched 15-epoch refits and prior diagnostics on the open roster')
if __name__=='__main__':main()
