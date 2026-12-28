"""Independent Prediction on CX3 CPU from fresh CUDA molecular features.

The only inputs from the first machine are the 27 fields produced in raw_packet19.
Archived output hashes are checked only after each forward pass.
"""
import argparse,os,time,sys,json,hashlib,resource,copy
from pathlib import Path
from types import SimpleNamespace as Box
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import raw_packet19 as bridge

SOURCE='bfc06e1d2ff77c9b'
LIVE='323c94f2f93092ede874eb113aaddad23c33ecea4f47cb9fce4c6e296a8acbbd'
OFFICIAL='acd303525c272622b09e9324a3df702e65ec7f4f0845f6cea6d604016b217160'
RESOURCES='9b7afb204f8fbe698474ac3dc2f0ba8616674ebec8d789547d43656e37181d8d'
ROSTER='df5d0ce6adb5132cfa3dd7282613d79d43a43f1af5432a0529321530f1d49d7a'
ROOT=Path(os.environ['XIX'])
OPS=Path(os.environ['WORK'])
PRIOR=Path(os.environ['LAST'])
DEST=ROOT/'results/independent/cold_start'/os.environ['REL']/os.environ['PBS_JOBID']
START=time.monotonic()
def status(*notes):
    print('REPLAY',*notes,round(time.monotonic()-START,3),'s',
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,3),'GiB',flush=True)
def verified(p,h):
    p=Path(p)
    assert bridge.hash_file(p)==h,p.name
    return p

def load_release():
    place=ROOT/'releases'/SOURCE
    f=place/'SHA256SUMS'
    assert bridge.hash_file(f)[:16]==SOURCE
    for row in f.read_text().splitlines():
        h,name=row.split('  ',1)
        assert not Path(name).is_absolute()and '..'not in Path(name).parts
        verified(place/name,h)
    sys.path.insert(0,str(place/'independent'))
    import widereg_run19 as run
    assert Path(run.__file__).resolve().parent==(place/'independent').resolve()
    return run

class Receiver:
    """Resume the observation boundary with the real fitted CPU models."""
    def __init__(self,raw,threads):
        from aigis.phase15.predictor import bind
        from aigis.phase15 import catalogue
        from aigis.phase17.stacked import Stack,Predictor
        from aigis.phase17.competition import Challenge
        assets=OPS/'resources'
        self.root=bind(assets)
        self.device=torch.device('cpu')
        self.axis=catalogue(assets)
        folder=PRIOR/'incumbent'
        checks=verified(folder/'challenge/checks.json',OFFICIAL)
        history=json.loads(verified(PRIOR/'receipts/live.json',LIVE).read_text())
        self.manifest=verified(folder/'models/fold0/independent.json',history['index'])
        for name,h in json.loads(checks.read_text()).items():verified(checks.parent/name,h)
        self._refinement=None;self.batch=None
        self.model=Stack.load(self.manifest,device=self.device,threads=threads)
        assert np.array_equal(self.axis.both.values,self.model.history.eligible)
        assert json.loads(self.manifest.read_text())['excluded']==0
        status('Native stack')
        self.inputs=raw.DATA
        Predictor.with_memory(self,self.inputs/'development.npz',self.inputs/'measured.npy',
                              competition=Challenge.load(checks.parent/'fold0'))
        status('Historical transfer')
        Predictor.with_witness(self,assets/'phase15_promotion_2026-12-20/witness/full')
        ref=OPS/'private/r16/core'
        Predictor.with_local(self,ref/'forests/solo01',ref/'tuned/solo_r1/map.npz',fold=-1)
        status('Local evidence')
    def review(self,raw):
        from aigis.phase17.stacked import Predictor
        index=verified(PRIOR/'checkpoint/fold0/panels.json',raw.PANEL0_SHA)
        Predictor.with_refinement(self,index,self.inputs/'development.npz',self.inputs/'measured.npy',rerank=True)
        status('Second stack')
    def _score(self,strings):
        from aigis.phase15._stack.nominations import top14
        from aigis.phase15.molecular.dose import order
        rec=self.batch
        assert rec is not None and strings==rec.smiles
        def solve(ids,score):return order(self.root,rec.batch.fp,ids,score,cohort='23',variant='count',beta=4.5)
        stage=self._refinement if self._refinement is not None else self.model
        return stage.predict(rec.batch,rec.graph,rec.text,supply=top14,dose_solver=solve,source=rec.prob)

def stages(app,engine):
    raw=app.raw;engine.review(raw)
    np.testing.assert_array_equal(engine.model.history.eligible,app.service.model.codes[:-1]>=0)
    calendar,head=app.temporal.act.prior(raw)
    current=raw.StudyCandidate(raw.CalendarCandidate(raw.OriginalCandidate(engine,**raw.arguments()),calendar),head)
    model=app.active.HistoricalGraph(current.candidate,app.service,app.threads)
    assert model.base.predictor is engine
    status('Candidate and graph model')
    return model

def check_legacy(engine,prefix):
    from aigis.phase17.stacked import Predictor
    truth=json.loads(verified(PRIOR/'receipts/live.json',LIVE).read_text())['checks']
    valid=[]
    for j,(text,expected)in enumerate(truth.items()):
        engine.batch=prefix[f'legacy_{j}']
        assert engine.batch.smiles==[text]
        result=Predictor.predict(engine,text)
        value=[int(k['protein_index'])for k in result]
        positions=[k['before_dose']for k in result]
        valid.append(dict(ids=value==expected['ids'],dose=positions==expected['positions'],
                changed=int(np.sum(np.asarray(value)!=np.asarray(expected['ids']))),
                hash=bridge.digest(np.array(value,dtype='i4'))))
        status('Legacy prediction',j,valid[-1]['ids'],valid[-1]['dose'])
    assert len(valid)==2
    return valid

def receive(folder,h):
    receipt=json.loads(verified(folder/'issued.json',h).read_text())
    cfg=receipt['settings']
    assert cfg['fingerprints']==RESOURCES and cfg['fixture']==ROSTER and cfg['legacy']==LIVE
    assert cfg['serialization']==bridge.hash_file(bridge.__file__)and cfg['assertions']
    assert cfg['numpy']=='2.4.6' and cfg['ceiling_mib']==45
    packets=receipt['records']
    assert set(packets)=={'legacy_0','legacy_1','raw54','repeat'}
    assert sum(v['packet']['bytes']for v in packets.values())<45*2**20
    items={}
    for name,row in packets.items():items[name]=bridge.restore(folder/(name+'.npz'),row['packet'])
    assert len(items['raw54'].smiles)==54
    assert items['repeat'].smiles==[items['raw54'].smiles[j]for j in (8,1,0,1,53)]
    return items

def test(model,prefix,arm):
    case=prefix[arm]
    model.base.predictor.batch=case
    packet,choices=model.one(case.smiles,fold=0)
    n=len(case.smiles)
    np.testing.assert_array_equal(case.batch.fp,packet.fp)
    assert packet.native.shape==(n,72)
    assert len(packet.skeleton)==8
    for name,z in packet.skeleton.items():
        assert z.shape==packet.native.shape and np.isfinite(z).all()
        assert not z[packet.native<0].any()and not z[packet.blocked].any()
    for name,x in choices.items():
        assert x.shape==(n,10)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<2637
        assert (np.diff(np.sort(x,axis=1),axis=1)>0).all()
        assert model.service.model.codes[x].min()>=0
        if name.startswith(('registered_','permuted_','alternative_','neutral_')):
            np.testing.assert_array_equal(x[packet.blocked],choices['graph'][packet.blocked])
            if name.endswith(('_admitted','_native')):
                np.testing.assert_array_equal(x[:,:5],choices[name.rsplit('_',1)[0]][:,:5])
    status('Predicted',arm,n,len(choices))
    return packet,choices

def write(home,item):
    f=home/'receipt.json'
    f.write_text(json.dumps(item,sort_keys=True,indent=1,allow_nan=False))
    status('Receipt',bridge.hash_file(f))

def process(opts):
    assert __debug__ and str(np.__version__)=='2.4.6'
    DEST.mkdir(parents=True,exist_ok=False)
    threads=min(6,int(os.environ['THREADS']))
    run=load_release()
    info=dict(stage=opts.mode,code=bridge.hash_file(__file__),packet_reader=bridge.hash_file(bridge.__file__),
        legacy_proof=LIVE,previous=SOURCE,pbs=os.environ['PBS_JOBID'],labels=0,
        environment=dict(torch=str(torch.__version__),numpy=np.__version__,device='cpu'))
    if opts.mode=='check':
        parts=run.prepare()
        raw=parts[3].act.installed()
        torch.set_num_threads(threads)
        value=Receiver(raw,threads)
        value.review(raw)
        info.update(eligible=int(value.model.history.eligible.sum()),seconds=time.monotonic()-START)
        assert info['eligible']==2117
        write(DEST,info)
        return
    assert len(opts.packet)==64 and opts.folder.isalnum()
    prefix=receive(ROOT/'workstation/independent/cold_start'/opts.folder,opts.packet)
    info.update(packet=opts.packet)
    app=run.load(threads,False);torch.set_num_threads(threads)
    engine=Receiver(app.raw,threads)
    info['legacy']=check_legacy(engine,prefix)
    # Preserve the result of a mismatch. No fixture re-entry or fallback
    # is allowed, even if floating point ties affect the reference.
    cold=stages(app,engine)
    packet,orders=test(cold,prefix,'raw54')
    control,any_order=test(cold,prefix,'repeat')
    receipt=DEST/'issued.npz'
    np.savez_compressed(receipt,native=packet.native,blocked=packet.blocked,
                        **{'result__'+k:v for k,v in orders.items()})
    info.update(issued=bridge.hash_file(receipt),methods=len(orders),q=len(packet.fp),protected=int(packet.blocked.sum()))
    # The earlier frozen fixtures may only enter at this point.
    expected=run.EXPECTED['54']
    archive=verified(ROOT/'workstation/joint/connected54/cases.npz',ROSTER)
    with np.load(archive,allow_pickle=False)as f:
        assert f['smiles'].tolist()==prefix['raw54'].smiles
        assert bridge.digest(f['rows'].astype('<i8'))==expected['identities']
        info['fingerprint_changed']=int((f['packed']!=packet.fp).sum())
        info['primary_changed']=int((f['packed'][:,0]!=packet.fp[:,0]).sum())
        info['slate_changed']=int((f['native']!=packet.native).sum())
        info['slate_set_changed']=int(np.sum((np.sort(f['native'],1)!=np.sort(packet.native,1)).any(1)))
    info['outputs']={}
    for name,h in expected['orders'].items():
        real='admit_true_screen'if name=='original_screen'else name
        x=orders[real]
        actual=bridge.digest(x.astype('<i4'))
        info['outputs'][name]=dict(hash=actual,match=bool(actual==h))
    loc=np.array([8,1,0,1,53])
    info['repeat']={name:int((x[loc]!=any_order[name]).sum()) for name,x in orders.items()}
    info['repeat_slate']=int((packet.native[loc]!=control.native).sum())
    info['query_identity']=int((packet.fp[loc]!=control.fp).sum())
    info['seconds']=time.monotonic()-START
    info['exact']=bool(all(x['ids']and x['dose']for x in info['legacy'])and all(x['match']for x in info['outputs'].values())
                      and not any(info['repeat'].values())and not info['primary_changed']and not info['slate_changed']
                      and not info['repeat_slate']and not info['query_identity'])
    write(DEST,info)
    assert info['exact'],'Forward completed, read parity evidence for exact status'
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','replay'])
    ap.add_argument('--folder',default='prefixA')
    ap.add_argument('--packet')
    with threadpool_limits(1,user_api='blas'):process(ap.parse_args())
