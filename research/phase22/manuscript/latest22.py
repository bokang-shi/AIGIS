"""Rebuild the dated PKIS1 extension without changing the frozen register."""
from pathlib import Path
import csv,io,hashlib,json,sys
from collections import Counter

E=Path(__file__).resolve().parents[1]/'evidence'
P=E/'kinase/family_check'
B=E/'register/repeat.tsv'
T=E/'register/latest.tsv'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf8',newline='')as stream:
        return list(csv.DictReader(stream,delimiter='\t'))


def pick(data,**fields):
    record,=[r for r in data if all(r[k]==v for k,v in fields.items())]
    return record


def rebuild():
    assert sha(B)=='9ed482a34f66995b77b6f39aa564d315c6a37721be27b7f32c2a6ee63e85e6f1'
    assert sha(P/'receipt.json')=='cef4f6fc4f57dc13751ec1bfaedf2ce69d2ee04350513a45e8a29c6f8e383933'
    for study in ['family_check','conditional','reassignment']:
        d=P.parent/study
        for file,m in json.loads((d/'receipt.json').read_text())['tables'].items():
            assert sha(d/file)==m['export'] and len(rows(d/file))==m['rows']
    old=rows(B);scores=rows(P/'scores.tsv');contrasts=rows(P/'paired.tsv')
    selected='split_support'
    best=pick(scores,study='pkis1',method=selected)
    assert best['n']=='184'and best['with_hits']=='123'
    value=float(best['map10'])
    for key,ref in [('R09858','ppb3_mean'),('R09876','ppb4_max')]:
        r=pick(old,key=key)
        assert r['metric']=='MAP@10' and r['subset']=='PKIS1' and r['now']=='behind'
        expected=pick(scores,study='pkis1',method=ref)
        advantage=pick(contrasts,method=selected,base=ref,metric='map10',group='pkis1')
        baseline=float(expected['map10'])
        change=value-baseline
        assert abs(baseline-float(r['opponent_score']))<1.e-10
        assert abs(change-float(advantage['delta']))<1.e-10
        r.update(method=selected,current=value,vs_phase20=value-float(r['phase20']),
                 advantage=change,relative_percent=100.*change/baseline,
                 low=advantage['lo'],high=advantage['hi'],now='ahead' if change>0 else 'behind',
                 source='kinase/family_check/scores.tsv',
                 scope='Same 364 measured addresses. Different training. Development selection. MAP averages over the 123 positives. Intervals omit selection.')
    assert Counter(v['now']for v in old)=={'ahead':17,'behind':4,'closed':2}
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(old[0]),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(old)
    return out.getvalue().encode('utf8')


if __name__=='__main__':
    assert __debug__
    result=rebuild()
    if sys.argv[1:]==['--new']:
        with T.open('xb')as stream:stream.write(result)
    assert T.read_bytes()==result
    print('Verified 23 historical follow-ups and three kinase experiment receipts.')
