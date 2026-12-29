"""Offline verification of the development summary, public source and receipts."""
from pathlib import Path
import csv,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def need(test,message):
    if not test:raise ValueError(message)
def equal(x,y):need(abs(float(x)-float(y))<3.e-9,str((x,y)))
def main():
    summary=HERE.parents[2]/'evidence/ranking_polar'
    idx=json.loads((HERE/'index.json').read_bytes())
    need(idx['version']==10 and digest(summary/'evidence.json')==idx['evidence'],'Evidence record')
    doc=json.loads((summary/'evidence.json').read_bytes())
    need(doc['development']and not doc['reserved_open']and not doc['production_changes'],'Scope')
    need(doc['protected']==15874 and not doc['older_changes'],'Eligible queries')
    need(doc['private_model']['pairs']==334 and doc['private_model']['contrasts']==55307,'Training')
    for key,v in [('shared_index',7),('legacy_index',8),('previous_index',9)]:
        need(digest(HERE.parent/('study_v%d'%v)/'index.json')==idx[key],key)
    pins={**doc['source'],'evidence_v10_22.py':doc['study']}
    seen=set()
    for item in idx['sources']:
        f=item['module'];need(f not in seen,f)
        p=HERE.parent/item['bundle']/'source'/f
        need(digest(p)==item['public_sha256'],f+' public digest')
        compile(p.read_bytes(),f,'exec')
        if f in pins:need(pins[f]==item['research_sha256'],f+' original digest')
        seen.add(f)
    need(set(pins)<=seen,'Source closure')
    tables={}
    for f,proof in doc['outputs'].items():
        p=summary/f
        if f=='sensitivity.tsv':
            # The public table spells missing fields as NA. Restore empty fields for the historic receipt.
            need(digest(p)=="bfcd75b8c9b9ce2d1b837e672fdae1dca4ae0951a4037b35620eb863bf671f5c",f+' export')
            original=p.read_bytes().replace(b'\r\n',b'\n').replace(b'\tNA',b'\t')
            need(hashlib.sha256(original).hexdigest()==proof['sha256'],f+' research record')
        else:
            need(digest(p)==proof['sha256'],f)
        with p.open(encoding='utf8',newline='')as h:rows=list(csv.DictReader(h,delimiter='\t'))
        need(len(rows)==proof['rows'],f+' row count')
        tables[p.stem]=rows
    need(len(tables['screen'])==4*(47+42),'Rule count')
    need(len(tables['frontier'])==len(tables['replay'])==4,'Reference count')
    for row in tables['frontier']:
        mode=row['slate']
        def records(tag):return [r for r in tables[tag]if r['slate']==mode]
        control=records('replay')[0]
        need(control['forecast']==control['expected']==doc['expected'][mode]==row['output'],'Forecast')
        need(control['incoming']==row['initial']and control['changed']==row['changed'],'Replay')
        need(control['n']=='18323'and row['n']=='21856'and row['positive']=='18164','Roster')
        exact=next(v for v in records('sensitivity')if v['filter']=='strict'and v['method']=='polarity')
        equal(row['map10'],exact['map10']);equal(row['choice'],exact['choice'])
        for k in ('a1','w1'):
            equal(int(row[k])-int(row['prior_'+k]),row['net_'+k])
        equal(float(row['map10'])-float(row['prior_map10']),row['map_delta'])
        equal(float(row['choice'])-float(row['prior_choice']),row['choice_delta'])
        equal(row['net_a10'],0);equal(row['net_w10'],0)
        g=records('groups')
        equal(sum(float(v['ap'])for v in g)/18164.,row['map_delta'])
        equal(sum(int(v['active'])for v in g),row['net_a1'])
        equal(sum(int(v['weak'])for v in g),row['net_w1'])
        need(sum(int(v['n'])for v in g)==int(row['changed']),'Every change assigned')
        need(next(v['active']for v in g if v['group']=='78')=='61','Focal stratum')
        for label in ('shuffle','date','endpoint','paper'):
            sample=[r for r in records('null_runs')if r['condition']==label]
            need(len(sample)==99,'Permutation count')
            for item in records('null_summary'):
                if item['condition']!=label:continue
                x=[float(a[item['quantity']])for a in sample]
                equal(min(x),item['low']);equal(max(x),item['high']);equal(statistics.mean(x),item['mean'])
                if item['quantity']=='corrected'and label in ('endpoint','date','paper'):
                    need(item['eq']=='99','Conditional focal controls')
        print(mode,row['map10'],row['net_a1'],row['net_w1'])
    print('Verified',len(tables),'tables and',len(seen),'source modules')
if __name__=='__main__':main()
