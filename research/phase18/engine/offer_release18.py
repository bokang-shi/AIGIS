"""Build a self-verifying model card and query-independent receptor states."""
from offer_join18 import *
from field_data18 import REFERENCE
from field_extract18 import donor_table,clean_history
from metric_service18 import PIN
from field_raw18 import LiveSurface
@torch.inference_mode()
def main():
 assert LOCAL and SCOPE=='publication'
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 tag='offer_delivery_1';store=M/'offer_release'
 if (J/(tag+'.json')).exists():verified(tag);return
 known=np.flatnonzero(active_bank());dev='cuda'
 inputs,versions=anatomy(dev,known)
 pack,teachers=load_pack(TRIO,8,known,inputs,versions,dev)
 models,counts,axis,reverse=pack
 a=store/'reference.npz'
 d=M/'episodes/assay.npz'
 assert PIN==FPIN and sha(d)==load(M/'metric/reference.json')['assay']
 truth=donor_table(clean_history(),active_bank(),238471)
 z=read(d)
 for key,arr in truth.items():np.testing.assert_array_equal(z[key],arr)
 idx=O/'episodes/donors/reference.npz';assert sha(idx)==REFERENCE
 history=read(idx,'index')['index'];assert len(history)==238471
 weights=np.stack([v.cpu().numpy()for m,v in models])
 assert weights.shape==(6,1593,3,160)
 save(a,weights=weights,counts=counts.cpu().numpy(),axis=known,index=history)
 book=dict(card=sha(a),metric=PIN,assay=sha(d),versions=versions,basis=REFERENCE,teachers=teachers,author=sha(Path(__file__)),
  guard=GUARD,models={},tree={},release=1)
 root=R/'remote/publication'
 for k in ('retrieval','exposure','potency','sign'):
  j=load(root/'journal'/('field_tree_'+k+'.json'));rel='models/field_trees/'+k+'.txt'
  h=sha(root/rel);assert h==j['files']['publication/'+rel]
  book['tree'][rel]=h
 for key,files in [(('offer_'+k+'_91153_8'),['offer/'+k+'_91153_8/e'+str(e)+'.pt'for e in ITERATIONS])for k in TRIO]+[
  ('field_fit_'+k+'_55001',['field/'+k+'_55001/model_5.pt'])for k in ('integrated','rare')]+[
  ('offer_fit_'+k+'_33517',['offer_fit/'+k+'_33517/epoch2.pt'])for k in ('full','specific','rescue')]:
  m=verified(key,False)
  for rel in files:
   f=M/rel;h=sha(f);assert h==m['files'][str(f.relative_to(R))]
   book['models'][rel]=h
 script=M/'offer_release/manifest.json'
 write(script,book)
 done(tag,[a,script],training=book['models'],trees=book['tree'],config=sha(script))
 stamp('release',sha(script),len(book['models']))
if __name__=='__main__':main()
