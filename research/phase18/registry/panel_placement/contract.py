"""Signed, prediction-only inputs for a placement check on two development rosters."""
from pathlib import Path
from types import SimpleNamespace as Box
import os,sys,time,json,hashlib,shutil
import numpy as np
HERE=Path(__file__).resolve().parent
CODE=HERE.parent.parent
ROOT=Path.home()/'Documents/Ballester-runtime'
A=ROOT/'aigis/phase18_2026-12-25'
SAVE=A/'registry/panel_placement'
SAVE.mkdir(parents=True,exist_ok=True)
BANK=A/'fixed/series'
RELEASE=A/'remote/models/fixed/series/service'
CASES=('supported_late','offaxis')
ORDERS=('sure_conditional','minimal_first_conditional')
N=20429
ARMS=(45100,2651)
LENGTH=(45119,2951)
AX='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
SHA={
 'market':'cb36202e7120cff2bc50ba8a694a73c8a3e12aea0a532d7f7fbfb4cd1b964fb2',
 'service.json':'9e3886434e4dc79234526641137e4689e6e1fa111cf34502af96415fd329998c',
 'history.npz':'e81aae91f4fef7d979c3c3a905e94e70a201fa01e72b85b1c9fe14a671d1e60f',
 'temporal18.py':'9fb2bb5ce92eb9e09a02d7bf8a03d48c53ed42bde89750181edb86d16dab5fac',
 'series_service18.py':'268f67b352cc9750da729cf65d4dc6af7d546e09e40204c1354fe1943016d597',
 'series_reception18.py':'01e4f7c25d222f1fc8092044f23da44e05315168a2ad34d3d52fdffc9bfb229d',
 'axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad',
 'common.npz':'4a5c810745e0ef2813a961b155a896859c5c09c1ad4cabdc9e15b41c87b24e3f',
 'compatible.npz':'b98d1d688d5a7d93be85b5c61f94103a7fd535592054acd7bfd3724b804a86da',
 'full_service.npz':'8e8553bcc3f5dc39995c38123a55d25ee8b2271eb2149b327a8ab6a6b8a5eda5',
 'offaxis_compatible.npz':'f671f1906afd60f9e1e8948e5a7a698d6ed04d48c631c5aae978493b1486ca32',
 'service_supported_top.npz':'a445bada4809aef3264c2b77352b1313a4500a857efe61a1608dab86117d5a23',
 'offaxis_panel.npz':'a4d56c83caf385c9564c4ddc6ae1afa959dbd0b63b226b3cc748a4bce7bea9f2',
 'integrated_supported_late.npz':'ca53e325f6b6f60203b71e45da69a1eb1ce40456f272485e9a7e5431b6ed4129',
 'integrated_offaxis.npz':'cecad770f4501b1af5e141d9f2915261a80b49be0e3a8253dfe0cb8cd34e2edb',
 'dual_supported_late.npz':'b5ed5d1186d6a9999f462552a273f756b0ecb72572e6bcb6f39ac5df5372b9fd',
 'dual_offaxis.npz':'9872678ee98266bac968b65b3313cb3b1bc6942362a41303acac01e338d31656',
 'refine_supported_late':'a5840e8ca5e0640470080715de73ef5893609d8eaa3178a1ec668a9407363138',
 'refine_offaxis':'a3486c5418eb2a736417d22b9519d94d425f1d17fe03b3fae1ff19a825630f6a',
}
def insist(ok,why='invalid result'):
 if not ok:raise ValueError(why)
def stamp(*args):print(time.strftime('%H:%M:%SZ',time.gmtime()),*args,flush=True)
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
 x=np.ascontiguousarray(x)
 return hashlib.sha256(x.view('u1')).hexdigest()
def pinned(p,key=None):
 expected=SHA[p.name]if key is None else SHA.get(key,key)
 insist(sha(p)==expected,'pin '+p.name);return p
def read(p,*fields):
 with np.load(p,allow_pickle=False)as f:return {k:f[k]for k in fields}
def item(p):return json.loads(p.read_text('utf8'))
def room():
 insist(shutil.disk_usage(SAVE).free>4.68*2**30,'storage floor')
def write(p,row):
 room()
 text=json.dumps(row,sort_keys=True,allow_nan=False,indent=1)+'\n'
 if p.exists():insist(p.read_text('utf8')==text,'immutable '+p.name);return
 with p.open('x',encoding='utf8',newline='\n')as f:f.write(text)
def save(p,d):
 room()
 if p.exists():
  with np.load(p,allow_pickle=False)as f:
   insist(set(f.files)==set(d))
   for k,v in d.items():same(f[k],v)
  return
 with p.open('xb')as f:np.savez_compressed(f,**d)
def same(x,y):np.testing.assert_array_equal(x,y)
def valid(ids,mask=None):
 insist(ids.ndim==2 and ids.shape[1]==10 and ids.dtype.kind in 'iu'and ids.min()>=0 and ids.max()<N)
 insist((np.diff(np.sort(ids.astype('i4'),axis=1),axis=1)>0).all(),'duplicate order')
 if mask is not None:insist(mask[ids].all())
def tables():
 for k in ('temporal18.py','series_service18.py','series_reception18.py'):pinned(CODE/'fixed'/k)
 card=item(pinned(RELEASE/'service.json'))
 insist(card['axis']==AX and card['training']==237348 and card['files']['history.npz']==SHA['history.npz'])
 with np.load(pinned(RELEASE/'history.npz'),allow_pickle=False)as h:
  k,v=json.loads(str(h['_index']))
  insist(k=='dict')
  def extract(name):
   key,keyname=dict(v)[name];insist(key=='item')
   return h[keyname]
  m=Box(axes=extract('axis'),known=extract('known'),compatible=extract('compatible'))
 insist(m.known.shape==m.compatible.shape==(N,)and m.axes.shape==(2637,))
 insist(m.known.dtype==m.compatible.dtype==bool and m.known.sum()==1593 and m.compatible.sum()==1353)
 insist((~m.compatible|m.known).all())
 same(m.axes,read(pinned(A/'registry/full/axis.npz'),'legacy_to_row')['legacy_to_row'])
 same(m.known,read(pinned(A/'registry/date/deploy/common.npz'),'group')['group']==2)
 return m
def subset(archive,ids):
 origin=archive['origin']
 insist((np.diff(origin)>0).all())
 loc=np.searchsorted(origin,ids)
 same(origin[loc],ids)
 return {k:v[loc]for k,v in archive.items()}
def ingredients(tag,m):
 ix=CASES.index(tag)
 source=A/'publication/results'
 packet=read(pinned(source/'market/selected.npz','market'),'origin','arm',*ORDERS)
 insist(packet['arm'].dtype==bool and len(packet['arm'])==sum(ARMS))
 index=np.flatnonzero(packet['arm']==(tag=='offaxis'))
 origin=packet['origin'][index]
 insist(len(origin)==ARMS[ix]and (np.diff(origin)>0).all())
 full={k:packet[k][index]for k in ORDERS}
 side=read(pinned(BANK/('offaxis_panel.npz'if ix else 'service_supported_top.npz')),
    'origin','legacy','supplement','safe','matches')
 same(side['origin'],np.arange(LENGTH[ix]))
 insist(side['safe'].dtype==bool and side['safe'].all()and not side['matches'].any())
 v=side['legacy']
 insist(v.min()>=0 and v.max()<len(m.axes)and (np.diff(np.sort(v,axis=1),axis=1)>0).all())
 vals=m.axes[v]
 same(side['supplement'],np.where((vals>=0)&m.compatible[vals.clip(min=0)],vals,-1))
 room()
 direct=read(pinned(source/'offer_orders'/tag/'full_specific_rescue_2_paired.npz','refine_'+tag),'origin','refine')
 body=subset(direct,origin)['refine'];valid(body,m.known)
 for k,x in full.items():
  valid(x);rank=m.known[x]
  same(x[rank],np.take_along_axis(body,(rank.cumsum(1)-1).clip(min=0),axis=1)[rank])
 integrated=read(pinned(source/'cross_assay'/('integrated_'+tag+'.npz')),
                   'origin','strict_restricted','strict_all_base','main_restricted')
 dual=read(pinned(source/'cross_assay'/('dual_'+tag+'.npz')),'origin','study_main_raw_reserve')
 same(integrated['origin'],dual['origin'])
 facts=subset(integrated,origin)
 facts.update(subset(dual,origin))
 for k in ('strict_restricted','main_restricted'):valid(facts[k],m.known)
 for k in ('strict_all_base','study_main_raw_reserve'):valid(facts[k])
 if ix:
  ref=read(pinned(BANK/'offaxis_compatible.npz'),'origin','study_main_raw_reserve','strict_all_base')
  same(ref['origin'],integrated['origin']);ref=subset(ref,origin)
 else:
  regs=BANK/'registered/evaluation'
  keys=('strict_restricted','strict_all_base','study_main_raw_reserve')
  ref=read(pinned(regs/'compatible.npz'),'origin',*(k+'__panel_mixture_protected'for k in keys))
  newer=read(pinned(regs/'full_service.npz'),'origin',*(k+'__protected'for k in keys))
  same(ref['origin'],origin);same(newer['origin'],origin)
  for k in keys:same(newer[k+'__protected'],ref[k+'__panel_mixture_protected'])
  ref={k:ref[k+'__panel_mixture_protected']for k in keys}
 ref.pop('origin',None)
 side=subset(side,origin)
 return Box(name=tag,rows=index,origin=origin,direct=body,orders=full,forecast=side,facts=facts,reference=ref)
if __name__=='__main__':
 m=tables()
 for k in CASES:
  d=ingredients(k,m)
  stamp(k,len(d.rows),sorted(d.reference),digest(d.origin))

