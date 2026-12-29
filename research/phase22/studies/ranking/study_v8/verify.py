"""Validate public checksums and reconstruct clustered contrasts from aggregates."""
from pathlib import Path
from collections import defaultdict
import argparse, csv, hashlib, json, math

HERE=Path(__file__).resolve().parent
def need(condition,description):
    if not condition:raise ValueError(description)
def checksum(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def close(a,b):
    need(abs(float(a)-float(b))<3.e-9,'Numerical check failed '+str((a,b)))
def verify(evidence,shared):
    m=load(HERE/'index.json')
    need(m['version']==8 and checksum(evidence/'evidence.json')==m['evidence'],'Evidence version')
    need(checksum(shared/'index.json')==m['shared_index'],'Shared sources')
    doc=load(evidence/'evidence.json')
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['legacy']and len(doc['models']['comparison']['receipts'])==4,'Missing prior comparison')
    pins={**doc['source'],'evidence_v8_22.py':doc['study']}
    seen=set()
    lookup={'study_v7':shared,'study_v8':HERE}
    for row in m['sources']:
        name=row['module']
        need(name not in seen,'Duplicate source entry')
        seen.add(name)
        p=lookup[row['bundle']]/'source'/name
        need(checksum(p)==row['public_sha256'],name+' digest')
        compile(p.read_text(encoding='utf8'),name,'exec')
        if name in pins:need(pins[name]==row['research_sha256'],name+' provenance')
    need(set(pins)<=seen,'Missing source file')
    tables={}
    for name,item in doc['outputs'].items():
        p=evidence/name
        need(checksum(p)==item['sha256'],name+' digest')
        with p.open(encoding='utf8',newline='')as f:rows=list(csv.DictReader(f,delimiter='\t'))
        need(len(rows)==item['rows'],name+' count')
        tables[p.stem]=rows
    items=tables['chemical_groups']
    need(len(items)==246 and len({v['group']for v in items})==246,'Group count')
    n=sum(int(r['molecules'])for r in items)
    need(n==6119 and sum(int(r['calls'])for r in items)==10753,'Pair denominator')
    main={r['method']:r for r in tables['pair_preferences']if r['subset']=='all'}
    for key in ('graph','paired','blend','repeated','substitute_chemical','substitute_documented'):
        score=sum(float(x[key])*int(x['molecules'])for x in items)/n
        close(score,main[key]['mean'])
        terms=[((float(x['repeated'])-float(x[key]))*int(x['molecules']),int(x['molecules']))for x in items]
        focus=sum(v for v,k in terms)/n
        close(focus,main[key]['repeated_minus_delta'])
        keep=sorted(terms,reverse=True)[3:]
        if abs(focus)>1.e-9:
            # For a tie at the boundary, raw precision can change the identity
            # of the removed cluster. The main contrast is always reconstructed.
            if sorted(terms,reverse=True)[2][0]-keep[0][0]>1.e-7:
                close(sum(v for v,k in keep)/sum(k for v,k in keep),main[key]['repeated_minus_minusthree'])
        print('Repeated minus',key,f'{focus:+.6f}')
    for mode in ('ind','joint'):
        scores={r['method']:r for r in tables['matched_scores']if r['mode']==mode and r['subset']=='mixed'}
        orders={r['method']:r for r in tables['ordered_assays']if r['mode']==mode and r['subset']=='mixed'}
        score=scores[mode+'__large__primary'];rank=scores[mode+'__ranked']
        need(int(score['positive'])==7617 and int(score['weak'])==8447,'Mixed population')
        for field,key in [('auroc','primary_roc_minus_delta'),('concordance','primary_within_minus_delta')]:
            for r in scores.values():close(float(score[field])-float(r[field]),r[key])
        for k in ['large__primary','ranked','contest__extend','mixture__primary']:
            close(scores[mode+'__'+k]['concordance'],orders[k]['within'])
            close(scores[mode+'__'+k]['auroc'],orders[k]['auc'])
        legacy=[r for k,r in scores.items()if '__lead_'in k]
        need(len(legacy)==9,'Legacy sign coverage')
        exposed=[r for r in tables['rank_exposure']if r['source']=='present_'+mode and r['rank_budget']=='10']
        for row in exposed:
            if row['subset']=='all':close(rank['concordance'],row['baseline'])
            if row['subset']=='missed':close(row['baseline'],.5)
        transfer=[r for r in tables['retrieval']if r['mode']==mode]
        need(len(transfer)==68,'Transposition coverage')
        need(all(int(r['net_a10'])==int(r['net_w10'])==0 for r in transfer),'Membership changed')
        print(mode,'mixed AUROC',score['auroc'],'within',score['concordance'],
                  'best sign under the same leader',max(r['auroc']for r in legacy))
    print('Verified',len(seen),'source modules and',len(tables),'aggregate tables')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shared',type=Path,default=HERE.parent/'study_v7')
    p.add_argument('--evidence',type=Path,default=HERE.parent/'evidence_v8')
    a=p.parse_args()
    verify(a.evidence,a.shared)
