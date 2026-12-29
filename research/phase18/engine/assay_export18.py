"""A private, portable collection of receptor tokens, historical priors and outcome models only."""
from cross_inputs18 import protein,FPIN
from cross_train18 import provenance,load_tensor
from assay_policy18 import MODES
from paths18 import *
import torch
def export():
 assert LOCAL and SCOPE=='publication'
 tag='assay_release'
 if (J/(tag+'.json')).exists():verified(tag);return
 torch.set_num_threads(2)
 base=M/'assay_release'
 bio,ix,digests=protein('cpu')
 a=base/'register.npz';f=base/'manifest.json'
 r=verified('structure_nomination_history')
 bank=O/'spatial/historical.npz';assert sha(bank)==r['files'][str(bank.relative_to(R))]
 v=read(bank,'cover_standard_mean','known','axis_sha256')
 assert np.array_equal(np.flatnonzero(v['known']),ix.numpy())
 save(a,tokens=bio[0][ix].numpy(),present=bio[1][ix].numpy(),kinds=bio[2].numpy(),supported=ix.numpy(),
      background=v['cover_standard_mean'],axis=v['axis_sha256'])
 data={};sources=provenance()
 for k in MODES:
  label=k+'_88391';ep=18 if k=='assay'else 2
  doc=verified('cross_assay_'+label)
  p=M/'cross_assay'/label/f'epoch{ep}.pt'
  key=sha(p)
  assert key==doc['files'][str(p.relative_to(R))]
  z=load_tensor(p);s=z['spec']
  assert s['source']==sources and s['inputs']==digests and s['reference']==FPIN
  assert s['view']==k and z['epoch']==ep
  data[k]=dict(name=label,epoch=ep,sha256=key,filename=p.name)
 write(f,dict(registered=sha(a),weights=data,reference=FPIN,method=sources,prior=sha(bank),
    chemistry='238471 screened historical molecules',panel='post-2023 experimental use',
    diagnostic_only=['shuffle'],rules=sha(Path(__file__).with_name('assay_policy18.py'))))
 done(tag,[a,f],manifest=sha(f),source=sha(Path(__file__)))
 print(sha(f),sha(a),a.stat().st_size)
if __name__=='__main__':export()
