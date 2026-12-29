"""Pairwise same-bank controls for the cross-group and reversal statistics."""
from extended_blindread22 import *
from receptor_polarity22 import assess as fixed
from reversal_joint22 import assess as reversal
from specific_subset22 import ROOT0,FIX,REV

def run():
    left=file(check(ROOT0/'fixed_paired.json',FIX));right=file(check(ROOT0/'orientation_paired.json',REV))
    d=questions();h=Audit()
    x,reg=scored(['common','chemical','reassigned','paired','transfer','documented','documented_chemical'],d)
    assert all(right['registry'][k]==v for k,v in reg.items())
    p,mask,ok,inside=comparisons(h,d,x)
    output={}
    for ref,models in [
        ('common',['chemical','reassigned','transfer','paired','pair_strict']),
        ('documented',['documented_chemical','common','pair_strict']),
        ('paired',['common','transfer','chemical','reassigned','documented','pair_strict'])]:
        scores={k:x[k]for k in [ref,*models]}
        f=fixed(d,h,ok,scores,ref)
        r={k:reversal(h,p,scores,mask['all'],1,k=='across',ref)for k in ('either','across')}
        m=paired_within(h,p,{'all':mask['all']},scores)['all']
        for panel,v in f.items():
            old=left['panels'][panel];assert old['roster']==v['roster']
            for k in scores.keys()&old['results'].keys():
                assert abs(old['results'][k]['macro']-v['results'][k]['macro'])<1e-12
        for key,v in r.items():
            old=right['diagnostic']['all_1_'+key];assert old['pair_indices']==v['pair_indices']
            for k in scores.keys()&old['table'].keys():
                assert abs(old['table'][k]['mean']-v['table'][k]['mean'])<1e-12
        output[ref]=dict(fixed=f,orientation=r,mixed=m)
    path=ROOT0/'comparators.json';assert not path.exists()
    report(path,dict(source=sha(Path(__file__)),receipts=reg,readers=[FIX,REV],questions=d.doc,contrasts=output))
    print(sha(path))
if __name__=='__main__':run()
