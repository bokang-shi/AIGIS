"""Query-only bridge from a qualified temporal service to supplied mixed orders.

No named rosters, evaluation files or other molecules are consulted. Supply the
same standardized parent representations and full supported order to both
branches, after upstream eligibility checks.
"""
import numpy as np
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
RELEASE='9e3886434e4dc79234526641137e4689e6e1fa111cf34502af96415fd329998c'
def require(ok,what):
 if not ok:raise ValueError('Invalid placement input: '+what)
def checked(ids,n):
 x=np.asarray(ids)
 require(x.shape==(n,10)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<20429,'shape or expanded axis')
 require(np.all(np.diff(np.sort(x.astype('i4'),axis=1),axis=1)>0),'duplicate target')
 return x
def place(panel,full,refine,forecast):
 """Replace compatible slots only. The supplied direct ranking must match the full list."""
 n=len(full)
 require(1<=n<=256 and panel.meta['axis']==AXIS and panel.meta['signature']==RELEASE,'service identity or batch size')
 full=checked(full,n);refine=checked(refine,n)
 known=panel.known;eligible=panel.compatible
 require(known.shape==eligible.shape==(20429,)and known.dtype==eligible.dtype==bool,'role array')
 require(known[refine].all(),'direct order')
 role=known[full]
 same=np.take_along_axis(refine,(role.cumsum(1)-1).clip(0),axis=1)
 require(np.array_equal(same[role],full[role]),'supported prefix differs from supplied order')
 dense=np.asarray(forecast['legacy'])
 require(dense.shape==(n,10)and dense.dtype.kind in 'iu'and dense.min()>=0 and dense.max()<len(panel.axes),'legacy addresses')
 require(np.all(np.diff(np.sort(dense.astype('i4'),axis=1),axis=1)>0),'duplicate historical target')
 raw=panel.axes[dense];mapped=np.where((raw>=0)&eligible[raw.clip(0)],raw,-1)
 require(np.array_equal(mapped,forecast['supplement']),'target projection')
 good=np.asarray(forecast['safe']);matches=np.asarray(forecast['matches'])
 require(good.shape==(n,)and matches.shape==(n,3)and good.dtype==matches.dtype==bool,'chemical safeguards')
 require(np.array_equal(good,~matches.any(1)),'inconsistent chemical eligibility')
 result=checked(panel.replace(full,refine,forecast),n)
 freeze=(~eligible[full])|(~good[:,None])
 require(np.array_equal(full[freeze],result[freeze])and np.array_equal(eligible[full],eligible[result]),'protected target change')
 return result
def predict(panel,smiles,packed,graph,text,refine,orders):
 """Return independent, named mixed orders. Load fixed.temporal18.load_panel once."""
 lines=[smiles]if isinstance(smiles,str)else list(smiles)
 require(1<=len(lines)<=256 and len(refine)==len(lines)and len(orders)>0,'molecule count')
 packet=panel.predict(packed,graph,text,smiles=lines)
 return {name:place(panel,full,refine,packet)for name,full in orders.items()}

