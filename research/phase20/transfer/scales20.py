"""Verified historical profiles covering all previously measured human proteins."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np, os, json, sys, multiprocessing as mp, time, hashlib
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import cxcontract19 as io

HERE=Path(__file__).resolve().parent
OLDER=Path(os.environ['XIX'])
HIST=OLDER/'results/transfer'
BANK=HIST/'balance_a'
DATA=HIST/'wide_a'
BIO=OLDER/'workstation/transfer/proto'
DST=Path(os.environ['XX'])/'results/transfer/field_a'
MODEL=Path(os.environ['XX'])/'models/transfer/field_a'
FAST=Path(os.environ['SCR'])/'transfer/field_a'
FILES=["79bf60c8ff1965ae35f8c88447d21b7c3dde61c77d65edd9248302a1127271ed","7e25d9ff8d21e300221fc743ce609b3b2cbaa58f8ba2984b5de20b1a13f6c56c","fa289b54bd1c0b185efff7e5ffdf6b8384e24afdfcd3e1763b472aecda602c25","aa6c6a34f31e6524658aabf2b36dbd08020a93bb16b6b586a0c4bbbb77867958","d661a41baa63d198d6b42d078d5245277472d481ac095a88bca6362784aa6455","adfab7ec43a9639fa4ef8233de3886981b64ae18b8efe80dc085b601df420324","6bdc695bc9a442f8d2fcc7e3e0a3ed87fdc43f26ac27b7f12f576c0d14a4a3ed","4a7aab1763b4563f49cb61d2ab2703709ba4bd9093779e19a6ddb61373989bb3","0e585282939644013f943476e965bd43f3150d877c57b417bc21086961bf787d","77411966784fbb75e47d69ce110c86165c9d658c7e468b0bdf0cc3fe101ac218","ee23de9c340acb7796629bd1686873a1c0f8cc8184e06b3b422668d76db0f0fa","636887a083f5047d83756b0455c0939b2b289e1290e6fb44cd18f77919a028cd","e62348509e027ca91e4eed0c7dc631e5241a4afac781d5acf67022cefadb2a2d"]
REG='887492f28b9eabcc866342754ab3031b1fafdbb09fadddfff9498c8917c33d6e'
FIRST,AFTER,N=20881,21470,1593
ALL=FIRST+AFTER
THREADS=int(os.environ['THREADS'])
CHANNEL=('old','wide','recent')
def read(path):return json.loads(path.read_text('utf-8'))
def cfg():
 c=io.environment();c.pretrained=OLDER/'inputs/transfer/seq/portable'
 return c
def prepare():
 c=cfg();years=io.years(c);observed=io.earlier_labels(c,years)
 registry=io.pin(BANK/'registry.json',REG)
 assert not registry['later_signs'] and registry['axis']==io.AXIS and registry['calendar']==io.CLOCK
 assert registry['chemical']['rows']==288539 and registry['chemical']['changed']==48552
 q=io.npfile(io.verified(BANK/'anchors.npz',registry['files']['anchor']),'row fold known train_group veto')
 order=np.r_[np.flatnonzero(years.train&~years.arm),np.flatnonzero(years.test&~years.arm)]
 io.equal(q.row,order,'dates')
 io.equal(q.train_group,observed.groups,'training groups')
 targets=np.flatnonzero(q.known)
 ix=np.searchsorted(targets,observed.t)
 assert len(targets)==N and q.known[observed.t].all()
 assert np.array_equal(np.unique(q.fold[:FIRST]),np.arange(7)) and (q.fold[FIRST:]==-1).all()
 assert len(np.unique(np.stack([q.train_group,q.fold[:FIRST]],1),axis=0))==len(np.unique(q.train_group))
 assert q.veto[:FIRST].sum()==5 and q.veto[FIRST:].sum()==75
 train=np.zeros((FIRST,N),dtype='i1')
 train[observed.q,ix]=observed.y.astype('i1')*2-1
 assert (train>0).sum()==21487 and (train<0).sum()==4497
 return dict(row=q.row,fold=q.fold,targets=targets,exclude=q.veto,earlier=train,swapped=observed.swap,
             training_groups=q.train_group,earlier_q=observed.q,earlier_i=ix,groups=years.component[order])
def protein(d):
 proof=io.pin(BIO/'catalogue.json',FILES[12])
 a=io.npfile(io.verified(BIO/'catalogue.npz',proof['output']),'axis token live seq_group names')
 assert str(a.axis)==io.AXIS and len(a.live)==20429 and a.token.shape[:2]==a.live.shape
 assert tuple(a.names[:5])==('sequence16','sequence24','sequence33','domain33','family')
 assert np.array_equal(a.live[:,8:12],a.live[:,12:16])
 ids=d['targets']
 return dict(token=a.token[ids],live=a.live[ids],sequence_group=a.seq_group[ids],names=a.names)
def raw(k):
 return FAST/f'full{k}.npy'
def make(k):
 note=io.pin(DATA/f'source{k}.json',FILES[k])
 assert note['scale']==2048 and note['slot']==k and not note['pilot'] and note['parent']==REG
 assert note['check']['errors']==0 and note['targets']==io.sig(meta['targets'])
 ref=raw(k);v=DST/f'full{k}.json'
 with np.load(io.verified(DATA/f'source{k}.npz',note['archive']),allow_pickle=False)as a:
  loc=a['loc']
  assert loc.min()>=0 and loc.max()<ALL and len(loc)==note['rows']
  assert note['address']==io.sig(loc)and note['roster']==io.sig(meta['row'][loc])
  if v.exists()and ref.exists():
   prior=read(v);assert prior['input']==FILES[k] and prior['code']==io.sha(Path(__file__))
   io.verified(ref,prior['array'])
  else:
   path=io.partial(ref)
   out=np.lib.format.open_memmap(path,mode='w+',dtype='u2',shape=(len(loc),N,3,15))
   for j,t in enumerate(CHANNEL):
    block=np.moveaxis(a[t],0,-1)
    assert block.shape==(len(loc),N,15)and block.dtype==np.uint16
    assert not (block[:,:,1:3]>block[:,:,:1]).any()
    out[:,:,j]=block
    del block
   out.flush();del out
   path.replace(ref)
   result=dict(input=FILES[k],code=io.sha(Path(__file__)),array=io.sha(ref))
   io.note(v,result)
 msg=io.sha(v)
 io.say('FULL',k,len(loc),msg)
 return loc,msg
def load():
 c=read(DST/'receipt.json');assert c['sources']==FILES and c['bank']==REG and c['code']==io.sha(Path(__file__))
 with np.load(io.verified(DST/'meta.npz',c['meta']))as f:
  a=NS(**dict(f))
 return a,c
def view(k,a,receipt):
 card=io.pin(DST/f'full{k}.json',receipt['profiles'][k])
 x=np.load(io.verified(raw(k),card['array']),mmap_mode='r')
 return x,a.index[a.slot==k]
def run():
 global meta
 for p in (DST,MODEL,FAST):p.mkdir(exist_ok=True,parents=True)
 meta=prepare();meta.update(protein(meta))
 io.say('VERIFIED',len(meta['targets']),meta['token'].shape)
 with ProcessPoolExecutor(max_workers=min(12,THREADS),mp_context=mp.get_context('fork'))as jobs:
  records=list(jobs.map(make,range(12)))
 meta['slot']=np.concatenate([np.full(len(x),i,'i2')for i,(x,sig)in enumerate(records)])
 meta['index']=np.concatenate([x for x,sig in records])
 np.testing.assert_array_equal(np.sort(meta['index']),np.arange(ALL))
 receipt=dict(meta=io.store(DST/'meta.npz',**meta),sources=FILES,bank=REG,
    code=io.sha(Path(__file__)),profiles=[sig for x,sig in records],has_2025_outcomes=False)
 io.say('SEALED',io.note(DST/'receipt.json',receipt))
if __name__=='__main__':
 with threadpool_limits(1):run()
