"""Rebuild the named 23-row follow-up from public summary files.

No external data or model is required. The check mode compares exact bytes.
A positive paired difference always favours AIGIS, including for Weak@10.
"""
import csv
import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import StringIO
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'evidence'/'register'
DATA={}
def rows(name):
    p=(ROOT.parent/'phase20'/'competition'/'evidence'/name if name=='revisited.tsv'
       else ROOT/'evidence'/name)
    s=p.read_text(encoding='utf-8-sig')
    DATA[name]=sha256(s.encode()).hexdigest()
    return list(csv.DictReader(StringIO(s),delimiter='\t'))

def one(name,**criteria):
    matches=[r for r in rows(name) if all(r[k]==v for k,v in criteria.items())]
    if len(matches)!=1:raise ValueError((name,criteria,len(matches)))
    return matches[0]

def pack(s):
    fp=StringIO()
    w=csv.DictWriter(fp,fieldnames=list(s[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(s)
    return fp.getvalue().encode()

def current(v,profile):
    code=v['key']
    baseline='revisited.tsv#'+code
    if v['result']=='unscored':return None
    if code=='R07629':
        root='c2/reporting/'
        name='breadth_mild_order'
        w=one(root+'metrics.tsv',method=name,primary='1')
        u=one(root+'metrics.tsv',method='PPB3_retrained')
        assert w['n']==u['n']=='100' and w['groups']==u['groups']=='85'
        d=one(root+'paired.tsv',method=name,base='PPB3_retrained',metric='hit1')
        assert (d['favourable'],d['unfavourable'])==('4','2')
        return name,w['hit1'],u['hit1'],d['low'],d['high'],root+'metrics.tsv',(
            'Prespecified research policy on previously reviewed clean drugs. Common D training. '
            'The separate D-only selection rule did not choose this policy.')
    if code=='R08446':
        if profile=='repeat':
            folder='f5_receptor/support/guardRepeatA/'
            filename=folder+'paired.tsv'
            r=one(filename,method='B_both_full',policy='fixed_MCC',reference='Komet',metric='precision')
            trial=one(folder+'summary.tsv',method='B_both_full')
            assert r['n']==trial['n']=='5340'
            assert trial['tp']=='1748.0' and trial['predicted']=='1842.0'
            assert abs(float(r['observed'])-float(trial['precision']))<1.e-9
            info=('B repeat after earlier inspection of the same evaluation. Equal bank counts on both '
                  'AIGIS panels. Komet uses different training. Alternative A loses on precision. '
                  'Paired crossed interval holds thresholds fixed.')
            return 'B_both_full',r['observed'],r['baseline'],r['low'],r['high'],filename,info
        filename='f5/ledger/primary.tsv'
        experiment,name=('H','B_cautious')if profile=='comparable'else ('D','eligible_cautious')
        r=one(filename,experiment=experiment,method=name,rule='mcc')
        b=one(filename,experiment='prior',method='Komet',rule='mcc')
        assert r['n']==b['n']=='5340'
        info=('Reciprocal six-bank sensitivity. Same held proteins and validation MCC selection. '
              'Secondary rule, different training resources.' if experiment=='H' else
              'Nominal only. Eligibility creates unequal validation and application reference counts. '
              'See the separate fixed-call comparison.')
        return experiment+'.'+name,r['precision'],b['precision'],r['precision_lo'],r['precision_hi'],filename,info
    if code in ('R08547','R08548','R08549','R08553'):
        filename='h1/metrics.tsv'
        opponent={'R08547':'ppb3_mean','R08548':'ppb3_max','R08549':'ppb4_max','R08553':'conplex'}[code]
        name='hybrid_certain_selective'
        metric='preference' if code=='R08553' else 'weak_returned'
        a=one(filename,subset='primary',metric=metric,method=name)
        b=one(filename,subset='primary',metric=metric,method=opponent)
        assert a['total_rows']==b['total_rows']==a['available']==b['available']==v['n']
        p=one('h1/contrasts.tsv',metric=metric,subset='primary',opponent=opponent,
              method=name,by='document')
        return name,a['mean'],b['mean'],p['low'],p['high'],filename,(
            'Top-ten Kd challenge. Common documents, different training sources. '
            'Concentrated effects. One conservative policy for the four Kd comparisons.')
    if code=='R09377':
        filename='h6/nested_a/summary.tsv'
        name='explore_order_reverse_16_0.3_all_0.95'
        a=one(filename,method=name);b=one(filename,method='PPB3')
        p=one('h6/nested_a/paired.tsv',method=name,against='PPB3',metric='order')
        return name,a['order'],b['order'],p['low'],p['high'],filename,(
            'Exploratory order maximum. Equal screens and receptor pairs. Other screens contribute training. '
            'A fixed two-rule average also leads numerically. PPB3 leads if rows are pooled.')
    if v['panel']=='I3':
        metric='map10' if v['metric']=='MAP@10' else 'auroc'
        opp='ppb3_mean' if 'PPB3' in v['competitor']else 'ppb4_max'
        folder='kinase/triangles/' if metric=='map10' else 'kinase/'
        filename=folder+'scores.tsv'
        name='ensemble__combined__light' if metric=='map10'else 'pool_dose0.35'
        a=one(filename,method=name,study='pkis1',sample='common')
        b=one(filename,method=opp,study='pkis1',sample='common')
        assert a['n']==b['n']=='184'and a['with_hits']==b['with_hits']=='123'
        d=one(folder+'paired.tsv',group='pkis1',method=name,base=opp,metric=metric)
        return name,a[metric],b[metric],d['lo'],d['hi'],filename,(
            'PKIS1 on the common 364 kinases. Different training histories. '
            'Development choice among signed policies. MAP averages over the 123 positives.')
    return v['method'],v['current'],v['opponent'],v['low'],v['high'],baseline,v['scope']

def number(v):
    if v is None or v=='':return 'NA'
    return format(float(v),'.12g')

def comparison(v,profile):
    z=current(v,profile)
    old=v['current']
    base=float(v['opponent'])
    direction=-1 if v['favourable']=='lower'else 1
    if z is None:
        method,score,lo,hi,source,info='closed',None,None,None,'revisited.tsv#'+v['key'],v['scope']
        gain=lift=relative=None
        result='closed'
    else:
        method,a,b,lo,hi,source,info=z
        assert abs(float(b)-base)<1.e-8
        score=float(a)
        gain=(score-base)*direction
        lift=(score-float(old))*direction
        relative=100.*gain/abs(base) if base else None
        result='ahead' if gain>1.e-10 else 'behind'if gain<-1.e-10 else 'level'
        # Old values are retained where the present study introduced no
        # eligible replacement. Do not silently choose a weaker reference.
        assert lift>=-1.e-8, (v['key'],lift)
        if lo and hi:assert float(lo)<=gain+1.e-7 and float(hi)>=gain-1.e-7
    return dict(key=v['key'],panel=v['panel'],benchmark=v['dataset'],subset=v['subset']or'all',
          n=v['n'],unit=v['unit'],opponent=v['competitor'],metric=v['metric'],direction=v['favourable'],
          historical=number(v['historical']),phase19=number(v['previous']),phase20=number(old),
          opponent_score=number(base),method=method,current=number(score),vs_phase20=number(lift),
          advantage=number(gain),relative_percent=number(relative),low=number(lo),high=number(hi),
          then=v['result'],now=result,source=source,scope=info)

def build():
    baseline=rows('revisited.tsv')
    assert len({v['key']for v in baseline})==len(baseline)==23
    assert Counter(v['result']for v in baseline)==Counter(ahead=10,level=1,behind=10,unscored=2)
    output={};counts={}
    for profile in ['comparable','sensitivity','repeat']:
        values=[comparison(v,profile)for v in baseline]
        summary=Counter(v['now']for v in values)
        assert summary['closed']==2 and sum(summary.values())==23
        counts[profile]={k:summary[k]for k in ['ahead','level','behind','closed']}
        output[profile+'.tsv']=pack(values)
    record=dict(design='One row per original deficit. The three ledgers differ only in the F5 rule.',
        previous=dict(ahead=10,level=1,behind=10,closed=2),current=counts,
        tables={k:sha256(v).hexdigest()for k,v in output.items()},utf8_lf=DATA)
    output['register.json']=(json.dumps(record,sort_keys=True,indent=2)+'\n').encode()
    return output

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true',help='write the released tables to the output folder')
    p.add_argument('--out',type=Path,default=DEST)
    a=p.parse_args()
    products=build()
    if a.write:a.out.mkdir(exist_ok=True,parents=True)
    for k,v in products.items():
        f=a.out/k
        if a.write:f.write_bytes(v)
        else:assert f.read_text(encoding='utf8').encode()==v,k
    print(json.loads(products['register.json'])['current'])
if __name__=='__main__':main()
