"""Process distinct ablations in small groups, sharing verified read-only inputs."""
import sys,os
from threadpoolctl import threadpool_limits
from fit_grid22 import run,BASE,MODELS,signed,sha,log

KEYS=[
 "direct",
 "biology",
 "matched",
 "union",
 "panel",
 "augmented",
 "augmented.placement",
 "full",
 "full.placement",
 "full_control",
 "cavity",
 "cavity.placement",
 "placebo",
 "domain",
 "domain.placement",
 "whole",
 "whole.placement",
 "pfam",
 "pfam.placement",
 "seq",
 "seq.placement",
 "esm",
 "esm.placement",
 "mf",
 "mf.placement",
 "pathway",
 "pathway.placement",
 "family",
 "family.placement",
 "physical",
 "physical.placement",
 "metadata",
 "metadata.placement",
 "structure",
 "structure.placement",
 "structure_control",
 "functional",
 "functional.placement",
 "sequence",
 "annotation",
 "panel.placement",
 "null_union",
 "reassigned",
 "augmented.alternate",
 "full.alternate",
 "structure_control.placement",
 "full_control.placement",
 "placebo.placement",
 "sequence.placement",
 "annotation.placement",
 "augmented.nullbio",
 "augmented.nullpanel",
 "union.nullpanel",
 "union.placement"
]
PANEL=[[3,4,40,41,42],[6,7,8,9,46],[10,11,12,47,43],[13,14,15,16,44],[17,18,19,20,48],[21,22,23,24,49],[25,26,27,28,52],[29,30,31,32,53],[33,34,35,45,36],[37,38,39,50,51]]
assert sorted(k for block in PANEL for k in block)==[k for k in range(len(KEYS))if k not in (0,1,2,5)]
def stage(index,a,b):
    failed=[]
    for number in PANEL[int(index)-1]:
        unit=f'bM{number:02d}';name=KEYS[number]
        d=BASE/unit;sealed=d/'verified.json'
        if sealed.exists():
            r=signed(sealed,sha(sealed))
            assert (r['name'],r['frame'],r['gram'])==(name,a,b)
            assert sha(d/'issued.npz')==r['scores']
            for k,info in r['roles'].items():
                assert sha(MODELS/unit/f'role{k}.txt')==info['model']
            log('RESTORED',number,name)
            continue
        try:run(unit,name,a,b)
        except Exception:
            import traceback
            traceback.print_exc()
            failed.append(name)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        stage(*sys.argv[1:])
