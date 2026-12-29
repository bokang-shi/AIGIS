"""Independent top-12 computation for the frozen 47,751-input development roster.

Preserve the original Joint shortlist as a distinct prior observation. Verify
mixed IDs, masks, all row alignments and source custody before exporting.
"""
from joint_panel_record18 import *
import first_ballot18 as api
OUTPUT=D/'first_study'/'local.npz'
def stage():
 spec=jsonread(SPEC);assert sha(SPEC)==SIG
 reg=D/'registration.npz'
 assert sha(reg)==spec['history']['registration']
 r=read(reg,'sources','origin')
 p=L/'first_study/mixed.npz'
 digest=jsonread(L/'decisions/mixed.json')['signature']['inputs']['first_study']
 assert sha(p.with_suffix('.json'))==digest
 c=jsonread(p.with_suffix('.json'))
 assert c['source']==SIG and c['models']==MODEL==api.HISTORY and sha(p)==c['data']
 assert all(sha(HERE/k)==h for k,h in c['code'].items())
 prev=read(p,'solo','original','index')
 for k,v in prev.items():assert stamp(v)==c['fields'][k]
 np.testing.assert_array_equal(prev['index'],np.arange(47751))
 assert tuple(DEV)==('offaxis','supported_late')
 names=read(D/'scorecard/independent.npz','known')['known']
 assert sha(D/'scorecard/independent.npz')==jsonread(D/'scorecard/packet.json')['files']['independent']
 out=dict(index=prev['index'],sources=r['sources'],origin=r['origin'],solo=prev['solo'],
          original=np.empty_like(prev['original']),axis_sha256=np.array(AXIS))
 assert not names[out['solo']].any()
 artifacts={}
 tested=[]
 assert np.array_equal(r['sources'],np.repeat([0,1],[2651,45100]))
 for j,group in enumerate(DEV):
  path=BASE/f'publication/results/horizon/aggregate_{group}.npz'
  assert sha(path)==spec['history']['horizon_'+group]
  rows=np.flatnonzero(r['sources']==j);ix=r['origin'][rows]
  assert len(np.unique(ix))==len(ix)
  with np.load(path)as f:
   np.testing.assert_array_equal(f['origin'][ix],ix)
   z=np.stack([f[k][ix]for k in api.CHANNEL],1)
  assert not names[z].any()
  result,scores=api.views(z)
  take=np.r_[5,29,5,0,len(ix)-1,np.random.default_rng(72033).permutation(len(ix))[:97]]
  small,w=api.views(z[take],batch=1)
  np.testing.assert_array_equal(small,result[take])
  np.testing.assert_array_equal(w,scores[take])
  old=prev['original'][rows]
  np.testing.assert_array_equal(old[:,0],result[:,0])
  changes=int((old!=result).sum())
  out['original'][rows]=result
  artifacts[group]=dict(horizon=sha(path),order=stamp(ix),n=len(rows),first_change=0,positions_change=changes,
     changed_rows=int((old!=result).any(1).sum()),features=stamp(z),singletons=len(take))
  print(group,len(rows),changes,flush=True)
  tested.append((rows[take],z[take]))
  del z
 assert sha(D/'first_study/training.json')==MODEL
 # The existing solo ranks were scored on individual feature sets with a
 # constant background. Check each role, duplicates and random singletons.
 library()
 predictor=api.independent(D/'first_study',threads=2)
 for ix,z in tested:
  replay,levels=predictor.solo(z,batch=16)
  np.testing.assert_array_equal(replay,prev['solo'][ix])
  assert np.isfinite(levels).all()
 if not OUTPUT.exists():
  temp=OUTPUT.with_suffix('.part')
  with temp.open('wb')as f:np.savez_compressed(f,**out)
  temp.replace(OUTPUT)
 with np.load(OUTPUT)as file:
  for k,v in out.items():np.testing.assert_array_equal(file[k],v)
 report=dict(axis=AXIS,source=SIG,registration=sha(reg),provenance=digest,training=MODEL,header=sha(OUTPUT),
    input_confirmed=artifacts,fields={k:stamp(v)for k,v in out.items()},bytes=OUTPUT.stat().st_size,
    implementation={k:sha(HERE/k)for k in ('joint_novel_api18.py','joint_novel_evidence18.py',
       'first_ballot18.py','first_ballot_record18.py','joint_panel_record18.py')})
 js=OUTPUT.with_suffix('.json')
 if js.exists():assert jsonread(js)==report
 else:write(js,report)
 print(OUTPUT,report['bytes'],report['header'],sha(js))
if __name__=='__main__':stage()
