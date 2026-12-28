"""Omitted-role stability with fixed per-molecule operator sizes, no outcomes."""
from copy import copy
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
from paired_role20 import release
from field_check20 import SOURCE

PRIOR='b658b384f22c343de767ab6f067192eea2665a9d188e22395018fbbc72673c31'
BEFORE='nUnitFP/19c937b4f6f872d8/344432.pbs-8'


def run():
    base=Path(os.environ['XX'])
    root=base/'results/native'
    dst=root/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    dst.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(release(base,SOURCE)/'native'))
    import acquisition_shape20 as s
    from acquisition_shape20 import read_request,check,need,durable,sha,select,evaluate,compare
    from acquisition_reader20 import separate
    from capture_install20 import install
    from capture_neighbours20 import OtherStudies
    from capture_search20 import Finite
    import acquisition_fields20 as methods
    check(methods.ordinary.__file__,methods.SOURCE)
    started=time.monotonic()
    need(os.environ['CUDA_VISIBLE_DEVICES']=='-1' and int(os.environ['THREADS'])>=12,'CPU-only test')
    _,population,signature=s.release()
    agent=s.Session(dict(mode='held',fold=0,threads=12,local_policy='historical'))
    witness=s.project(agent)
    need(set(witness.readers)=={'rank','selective','donor'} and agent.footprint['role']==0 and
         agent.footprint['donors']==13742,'Wrong role')
    cap=install(agent,population=root/population,signature=signature)
    need(cap.witness is witness and type(cap.other)is OtherStudies and type(cap.excess)is Finite,
         'Unexpected reader binding')
    witness.readers=separate(witness.readers)
    original=cap.other
    library=cap.excess
    cap.other=copy(original)
    cap.excess=copy(library)
    cap.other.lookup=lambda *a:methods.emit_signed(original,*a)
    cap.excess.score=lambda *a:methods.emit_finite(library,*a)
    tests={}
    records={}
    # The independent inputs are issued before referring to the old tests.
    for tag,n,pin in reversed(s.CONTROL):
        head=base/'inputs/native'/tag/'held'
        check(head/'request.json',pin)
        values,meta=read_request(head)
        need(meta['fold']==0 and meta['mode']=='held' and n==len(values['fp']),'Unexpected request')
        index=np.arange(n)
        label=f'fields{n}'
        full=evaluate(agent,values,dst,label)
        records[n]=label
        for key,take in [('single',index[:1]),('reversal',index[::-1].copy())]:
            other=evaluate(agent,select(values,take),dst,label+'_'+key)
            tests[label+'_'+key]=compare(full,other,take,same_library=key=='reversal')
            del other
        durable(dst/(label+'_check.json'),dict(cases=tests,request=pin))
    old=root/BEFORE
    review=json.loads(check(old/'summary.json',PRIOR).read_text())
    need(review['stage']=='F'and review['held_role']==0 and review['labels']==0,'Unmatched test')
    against={}
    for n,label in records.items():
        # Fields in these per-call notes are range-checked and their hashes
        # retained as additional provenance. They are not evaluation inputs.
        current=dst/(label+'.json')
        current_reads=json.loads(current.read_text())['keys']
        for method in ('batch','unit'):
            prior=old/f'{n}_{method}.json'
            earlier=json.loads(prior.read_text())['keys']
            need(set(earlier)==set(current_reads)and len(earlier)==94,'Different schema')
            changed=[k for k in earlier if current_reads[k]!=earlier[k]]
            against[f'{n}_{method}']=dict(previous=sha(prior),updated=sha(current),differences=changed)
    summary=dict(script=sha(__file__),implementation=sha(methods.__file__),configuration=SOURCE,scope=0,
        labels=0,comparisons=tests,previous=PRIOR,hashes=against,seconds=time.monotonic()-started,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    durable(dst/'summary.json',summary)
    print('Role audit',sha(dst/'summary.json'),flush=True)


if __name__=='__main__':
    run()

