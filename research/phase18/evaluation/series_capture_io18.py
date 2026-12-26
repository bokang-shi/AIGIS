"""Storage and cohort contracts for library capture. All scores unlabelled."""
import os,json,hashlib,time
from pathlib import Path
import numpy as np
import series_dense_io18 as roots
from series_dense_io18 import sha,stamp,pin,load,read,save,text,HERE,AXIS
K,N,S,F=18836,47751,12,8
BUDGET=(184,1884)
AX='e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'
PF='b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd'
RECORD='4dfb08873ffa4b32b631643defdc58aad15c28aea723303f77f4f276c3a627f6'
LATER='6d455b733f175df1d24b14c13e928c1d37661cb75ea4817249b8c252a2bd9f4d'
RAW=(
 'b02b7cdc1a8e0512a49f32d4dc052a0d988b1a8c7e982634f6f664569ba9c3f6',
 'd8fc4647a3b98c6179afe178b33c5e10f12e452658af88911ccb9e9ebe9f4465',
 'c450d3ca98022de4be6f2dc035400fa2c1c7ff105e8492580b6d777f8bcd709a',
 '04f66826c19c4c4ef4316631076f8946f4db6ddb007157bf7df4f9886e14717d',
 '0b9ef2c43e32bef62d0c64804ca45880122f0274bbaae46c35baa11dd6193a77',
 'ee731b0573167bcf46b1a6953a36101e891219fc5f127dab709b2335db515347',
 'e6a98146154513b66e7442fe5016760e5a0c5af02b3b213aa6a9fd31bb0eaf47',
 'bc5188ee99453ea0efc788b3fc0c20493113520fb36b90809e8557c8adcd636b')
def root(local=False):return roots.locations(local)[-1]/'first_library/paced/capture'
def scratch():return roots.scratch()/'capture'
def domain(local=False):return roots.locations(local)[2]/'registry/full'
def roster(local=False):return roots.locations(local)[1]/'evaluation/broad_joint/rarity'
def packets(local=False):
 r=roster(local)
 m=pin(r/'orders.npz',RECORD);t=pin(r/'forward.npz',LATER)
 return m,t
def segments(slot):
 assert 1<=slot<=S
 return (slot-1)*K//S,slot*K//S
def span(j):
 assert 0<=j<8
 return j*N//8,(j+1)*N//8
def response(j):
 source=roots.archive()/'paced/dense'/('screened_'+str(j))
 card=load(pin(source.with_suffix('.json'),RAW[j]))
 profile=read(pin(source.with_suffix('.npz'),card['profile']),'origin','axis','prior')
 path=pin(roots.scratch()/'paced'/('screened_'+str(j)+'.npy'),card['dense'])
 start,end=span(j);np.testing.assert_array_equal(profile['origin'],np.arange(start,end))
 assert card['rows']==end-start and card['risk']==K and profile['prior'].shape==(5,K)
 data=np.load(path,mmap_mode='r',allow_pickle=False)
 assert data.shape==(end-start,6,K)and data.dtype==np.float16
 return profile,data
def field_path(slot,j):return scratch()/('block_%02d'%slot)/('queries_%d.npy'%j)
def source_code():
 return {k:sha(HERE/k)for k in ('series_dense_io18.py','series_capture_io18.py','series_capture_prepare18.py','LIBRARY_CAPTURE_PLAN.md')}
def state():
 return dict(code=source_code(),guard=AXIS,axis=AX,pfam=PF,mixed=RECORD,forward=LATER,raw=list(RAW),channels=F,budgets=list(BUDGET),width=S)
def receipt():
 card=load(root()/'source.json')
 assert card['source']==state()
 return card
def fetch(slot):
 start,end=segments(slot);data=np.empty((N,F,end-start),'f2')
 card=receipt();all0=read(pin(root()/'scales.npz',card['scales']))
 for j in range(8):
  low,high=span(j)
  v=load(pin(root()/f'query{j}.json',card['shards'][j]))
  p=pin(field_path(slot,j),v['matrix'][slot-1])
  raw=np.load(p,allow_pickle=False,mmap_mode='r')
  assert raw.shape==(high-low,F,end-start)and raw.dtype==np.float16
  data[low:high]=raw;del raw
 return card,all0,data

