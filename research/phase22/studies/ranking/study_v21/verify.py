"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_distance'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==21 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9),('antecedent',10),('calendar_index',11),('orders_index', 12),('incidence_index', 13),('raw_index', 14),('context_index', 15),('survey_index', 16),('fusion_index', 17),('native_index', 18),('risk_index', 19),('specificity_index', 20)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v21_22.py':doc['study']}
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
    need([doc[k]for k in ('later','active','mixed','targets','calibrated')]==[18323,14631,6119,2117,30900],'Scopes')
    for rows in tables.values():need(all(all(v.strip()for v in r.values())for r in rows),'Missing marker')
    need(doc['filter']['admissible']==30900 and doc['filter']['blocked']==doc['guard']['mask'],'Training eligibility')
    need(doc['guard']['members']==440759 and doc['guard']['kept']==426164,'Framework roster')
    need(len(tables['fits'])==12 and len(tables['resized_partitions'])==14,'Forecast controls')
    for r in tables['fits']:need(int(r['features'])=={'full':85,'union':168}[r['arm']],'Feature count')
    for r in tables['decomposition_subgroup']:
        equal(float(r['last_map'])-float(r['first_map']),r['delta'])
        equal(float(r['retained'])+float(r['entered'])-float(r['left']),r['delta'])
    for r in tables['transfer_platform']:need(r['within_prior_tolerance']=='False','Cross-device limitation')
    for r in tables['policies_effects']:
        equal(float(r['after'])-float(r['before']),r['net'])
        equal(float(r['delta']),float(r['net'])/(int(r['n'])if r['metric']in ('a10','w10')else 1))
    for r in tables['resized_partitions']:
        need(int(r['already_distant'])+int(r['contrast_affected'])==18323,'Eligible rows')
        need(int(r['owners'])==17578,'Library owners')
    def effects(table,anchors,field,a,b,k,delta):
        for r in table:
            m=r[k];n=int(r['n'])
            weight=n if m[0]in ('a','w')else 1
            x=anchors[r[field],r[a]];y=anchors[r[field],r[b]]
            equal((float(y[m])-float(x[m]))/weight,r[delta])
    scaled={(r['study'],r['name']):r for r in tables['resized_operating_points']if r['stage']=='mean'}
    effects(tables['resized_bootstrap'],scaled,'study','first','second','outcome','effect')
    held={(r['study'],r['arm']):r for r in tables['peer_scores']}
    effects(tables['peer_effects'],held,'study','comparison','reference','metric','effect')
    for k in ('Guard','Dated'):
        base=[r for r in tables['peer_controls']if r['study']==k]
        need(len(base)==9 and len(set((r['target'],r['row'],r['primary'])for r in base))==1,'Common proposals')
        same={r['similarity']for r in base if r['arm'].startswith('null_')or r['arm']in ('far','next_reweighted')}
        need(len(same)==1,'Matched weights')
        for name,s in [('product','product'),('safeguard','safeguard')]:
            for field in ('map10','choice','a1','w10','a10'):
                equal(held[k,'far_'+name][field],scaled[k,'full_union_'+s+'_limited'][field])
    for r in tables['interactions']:
        equal(float(r['full'])-float(r['reduced']),r['gap'])
        if r['condition']=='all'and r['metric']=='map10'and r['contrast']=='extra':
            x=r['study'];s=r['size']
            def delta(t):return float(scaled[x,t+'_union_product_limited']['map10'])-float(scaled[x,t+'_full_product_limited']['map10'])
            equal(delta('full')-delta(s),r['gap'])
    print('Verified earlier training, dated transfer, graph controls, library sizes and AP decomposition')
if __name__=='__main__':main()
