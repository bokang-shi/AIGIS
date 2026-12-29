"""Scale the historical H reference to every registered role-zero molecule.

This is a technical reconstruction under the legacy calibration history. No
role labels, archived orders or identities are supplied as model features.
The query packets contain E molecular encodings of the original SMILES.
"""
from pathlib import Path
import sys,os,time,hashlib,json,gc,resource
from types import SimpleNamespace
from copy import copy
import numpy as np
from io22 import log,save,sha,note,OUT,provenance,signed,load

FAST='fbe3ac01ec8082354501556116e6bbf0d88b239aaebbf07367ccad96d338843e'
PLAN='7d2f5bfee024f682c0fc334d96bc0b549f1a9af414491acdfd4a163863488719'
BASE=Path(os.environ['XX'])
FOLDER=OUT/'technical_h'
def mount():
    path=BASE/'releases'/FAST[:16]
    assert sha(path/'SHA256SUMS')==FAST
    for line in (path/'SHA256SUMS').read_text().splitlines():
        pin,f=line.split('  ',1)
        assert sha(path/f)==pin
    sys.path.insert(0,str(path/'native'))
    from paired_role20 import release
    from field_check20 import SOURCE
    sys.path.insert(0,str(release(BASE,SOURCE)/'native'))
    os.environ['SCR']=os.environ['XX_SCR']
    from contract20 import check,read_request
    manifest=signed(BASE/'inputs/native/alignF/historical.json',PLAN)
    assert manifest['blocks']==30 and manifest['study']=='historical' and manifest['variant']=='expert448'
    panels=[{k:block[k] for k in ('count','label','request')} for g in manifest['requests'] for block in g['blocks']]
    assert len(panels)==30 and sum(b['count'] for b in panels)==4581
    return panels

def session():
    start=time.monotonic()
    import acquisition_shape20 as s
    import acquisition_fields20 as fields
    import acquisition_tile20 as tile
    from acquisition_reader20 import separate
    from capture_install20 import install
    from capture_neighbours20 import OtherStudies
    from capture_search20 import Finite
    from contract20 import check
    from fast_held20 import TILE
    check(tile.__file__,TILE)
    check(fields.ordinary.__file__,fields.SOURCE)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and int(os.environ['THREADS'])>=12
    _,population,signature=s.release()
    agent=s.Session(dict(mode='held',fold=0,threads=12,local_policy='historical'))
    witness=s.project(agent)
    assert set(witness.readers)=={'rank','selective','donor'} and agent.footprint['role']==0 and agent.footprint['donors']==13742
    cap=install(agent,population=BASE/'results/native'/population,signature=signature)
    assert cap.witness is witness and type(cap.other)is OtherStudies and type(cap.excess)is Finite
    witness.readers=separate(witness.readers)
    original=cap.other
    cap.other=copy(original)
    cap.other.lookup=lambda *a:fields.emit_signed(original,*a)
    tile.install(SimpleNamespace(capture=cap))
    import acquisition_fast20 as service
    check(service.__file__,'4454bc515410672be3d67d7bd0d0d85ad7c11416898955c4d00789b0974e1cdd')
    check(service.packed.__file__,service.PACKED,lf=True)
    check(service.views.__file__,service.VIEWS,lf=True)
    agent.fast=service.packed.install(agent,12)
    agent.donors=service.views.activate(agent)
    log('Packed H ready',round(time.monotonic()-start,2),agent.donors.bytes)
    return agent

def unpack(root,items):
    if type(root)==int:return items['x'+str(root)]
    if isinstance(root,list):return tuple(unpack(t,items) for t in root)
    return {k:unpack(v,items)for k,v in root.items()}
def freeze(packet,orders):
    arrays={}
    def pack(x):
        if isinstance(x,dict):return {k:pack(v) for k,v in x.items()}
        if isinstance(x,tuple):return [pack(v) for v in x]
        assert isinstance(x,np.ndarray) and len(x)==len(packet.fp) and not x.dtype.hasobject
        i=len(arrays);arrays['x'+str(i)]=x
        return i
    keys=('native','fp','x','blocked','distant','primary','legacy','review','raw','similarities','components','challenge','skeleton')
    layout=pack((dict((k,getattr(packet,k))for k in keys),orders))
    restored,again=unpack(layout,arrays)
    for k,v in orders.items():np.testing.assert_array_equal(again[k],v)
    arrays['strings']=np.asarray(packet.strings,dtype='U')
    arrays['names']=np.asarray(packet.names,dtype='U')
    assert len(arrays['strings'])==len(packet.fp)
    return layout,arrays
def emit(block,idx,engine):
    from contract20 import read_request,check
    path=BASE/'inputs/native'/block['label']/'held'
    check(path/'request.json',block['request'])
    prefix,meta=read_request(path)
    assert meta['mode']=='held' and meta['fold']==0 and len(prefix['fp'])==block['count']
    log('RECEIVED',idx,block['count'])
    t=time.monotonic()
    packet,orders=engine.predict(prefix)
    dt=time.monotonic()-t
    np.testing.assert_array_equal(packet.fp,prefix['fp'])
    assert len(orders)==59 and packet.role==0 and len(packet.names)==204
    schema,arrays=freeze(packet,orders)
    destination=FOLDER/f'{idx}.npz'
    pin=save(destination,**arrays)
    receipt={**provenance(__file__),'source':FAST,'requests':PLAN,'block':block,'serial':idx,'packet':pin,
             'layout':schema,'seconds':dt,'donors':13742,'labels':False,'archive_decisions':False,
             'peak_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    log('ISSUE',idx,round(dt,2),destination.stat().st_size,note(destination.with_suffix('.json'),receipt))

def run(slot,count):
    panels=mount()
    FOLDER.mkdir(parents=True,exist_ok=True)
    engine=None
    for idx in range(slot-1,len(panels),count):
        rec=FOLDER/f'{idx}.json'
        if rec.exists():
            value=json.loads(rec.read_text())
            assert value['block']==panels[idx] and value['packet']==sha(rec.with_suffix('.npz'))
            assert value['code']==provenance(__file__)['code'] and value['source']==FAST
            continue
        if engine is None:engine=session()
        emit(panels[idx],idx,engine)
        gc.collect()
if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]))
