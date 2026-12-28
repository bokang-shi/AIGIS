"""Packed post-encoder H on 326 distinct inputs with independently formed libraries.

Receivers and their prior alerts never enter inference as benchmark addresses.
Compares to the official release only after all 54, 326 and single outputs are issued.
The legacy XV and XVI choices still make this an engineering check only.
"""
from copy import copy
import json, os, resource, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from paired_role20 import release
from field_check20 import SOURCE

PLATE='7ecaa5ba131c9701b6067ae297c62b9d1ce6720f874f6000047421f12c1f3b18'
ROWS='b68c8c6ec2b732b24fba4af62a9159c3c781a96f14526304e8caef1c2e6dd0e9'
TILE='57defee77bd5f4918be4623e5c3cbfd5bffc008151563cbc46a4cc7f52b71603'
MIDDLE=('scope112_expert448',112,'e7062294b5f73f8188d8dd783db888fffe97a8fded4b431ce4fdf64a013ffc73')
CONTROL='nFullF326/f794d031369886d9/344581.pbs-8'
PROOF='13752490b8b138605ca33913e07fe451ec7a68865dab4e04c9ab21635eeb8a1d'
RESULT='b48c8a8f362eb0b561a14bc8ff2035289d045617d6c6c3df7b8003db8fc3900e'


def main():
    t=time.monotonic()
    home=Path(os.environ['XX'])
    root=home/'results/native'
    dst=root/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    dst.mkdir(exist_ok=False,parents=True)
    sys.path.insert(0,str(release(home,SOURCE)/'native'))
    import acquisition_shape20 as s
    import acquisition_fields20 as fields
    import acquisition_tile20 as tile
    from acquisition_reader20 import separate
    from capture_install20 import install
    from capture_neighbours20 import OtherStudies
    from capture_search20 import Finite
    from contract20 import need,check,sha,combine,select,durable,read_request
    check(tile.__file__,TILE)
    check(fields.ordinary.__file__,fields.SOURCE)
    need(os.environ['CUDA_VISIBLE_DEVICES']=='-1' and int(os.environ['THREADS'])>=12,'CPU required')
    configs=(s.CONTROL[0],MIDDLE,s.CONTROL[1])
    requests=[]
    for tag,n,pin in configs:
        path=home/'inputs/native'/tag/'held'
        check(path/'request.json',pin)
        query,meta=read_request(path)
        need(meta['mode']=='held' and meta['fold']==0 and len(query['fp'])==n,
             'Unrecognized pre-panel registration')
        requests.append(query)
    _,population,signature=s.release()
    agent=s.Session(dict(mode='held',fold=0,threads=12,local_policy='historical'))
    witness=s.project(agent)
    need(set(witness.readers)=={'rank','selective','donor'} and agent.footprint['role']==0 and
         agent.footprint['donors']==13742,'Population mismatch')
    cap=install(agent,population=root/population,signature=signature)
    need(cap.witness is witness and type(cap.other)is OtherStudies and type(cap.excess)is Finite,
         'Unexpected capture binding')
    witness.readers=separate(witness.readers)
    original=cap.other
    cap.other=copy(original)
    cap.other.lookup=lambda *a:fields.emit_signed(original,*a)
    tile.install(SimpleNamespace(capture=cap))
    import acquisition_fast20 as service
    check(service.__file__,'4454bc515410672be3d67d7bd0d0d85ad7c11416898955c4d00789b0974e1cdd')
    check(service.packed.__file__,service.PACKED,lf=True)
    check(service.views.__file__,service.VIEWS,lf=True)
    response=service.packed.install(agent,12)
    donors=service.views.activate(agent)
    setup=time.monotonic()-t
    print('Packed check',setup,donors.bytes,flush=True)
    short=s.evaluate(agent,requests[0],dst,'short')
    single=s.evaluate(agent,select(requests[0],np.array([0])),dst,'single')
    combined=s.evaluate(agent,combine(requests),dst,'combined')
    checks={'singleton':s.compare(short,single,np.array([0]),same_library=False),
            'independent':s.compare(combined,short,np.arange(54),same_library=False)}
    # Every post-encoder model result has been recorded. This final stage
    # compares against independently issued H. It cannot affect any forecast.
    proof=root/'nHeldPairs/9a87c0f6dcd29866/346008.pbs-8'
    pins={'backward':'7cccedf4cdf3ef481087d56b5bc9b4b451e17c76c5a7200f757711eae44016e8',
          'roll54':'55abab6b1d3201724322b92e3a9760150aef41cc42ac05014595e9f4c0f011e7'}
    for key,data,n in [('backward',combined,326),('roll54',short,54)]:
        ref=json.loads(check(proof/(key+'_saved.json'),pins[key]).read_text())
        with np.load(check(proof/(key+'_all.npz'),ref['packet']),allow_pickle=False)as z:
            checks[str(n)]=s.compare(dict(z),data,np.arange(n),same_library=True)
    runs={}
    for k in ('short','single','combined'):
        path=dst/(k+'.json')
        receipt=json.loads(path.read_text())
        runs[k]=dict(n=receipt['rows'],call=sha(path),independent=receipt['independent_s'],
                     joint=receipt['joint_s'])
    summary=dict(historical=True,ordered=False,measured=False,manifest=SOURCE,
        role=0,history=13742,script=sha(__file__),service=sha(service.__file__),reference=pins,
        setup_seconds=setup,elapsed=time.monotonic()-t,runs=runs,checks=checks,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    durable(dst/'summary.json',summary)
    print('Issued H check',sha(dst/'summary.json'),flush=True)
    need(not any(case['differences']for case in checks.values()),'Changed post-encoder values')


if __name__=='__main__':main()

