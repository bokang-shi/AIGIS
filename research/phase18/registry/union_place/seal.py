"""Build or re-verify the private transfer list. Does not access the network."""
from impact import *
IMPACT='47dbb71358c214ce4fb4995e74a9bacc157b455ef1f2242198d921626031f6a3'
NULL='d34c91235754ed9ec4adcb08e2ac2878cbce558355ebc9950ab1737720fc8dac'
def main():
 u=light()
 f=c.item(c.pinned(OUT/'impact.json',IMPACT));g=c.item(c.pinned(OUT/'null.json',NULL))
 c.insist(f['forecast']==g['roles']==PORTABLE and g['source']==f['code'])
 c.pinned(CODE_UNION/'impact.py',f['code']);c.pinned(CODE_UNION/'conditional_null.py',g['code'])
 q=strict_masks(u)
 for name in PANELS:
  s=f['checks'][name];z=g['results'][name]
  c.insist(z['identity']==s['identity'])
  m=s['results'][SELECT]['metrics']
  for key in ('map10','active','weak','hit1'):c.insist(abs(m[key]-z['controls']['fixed_members'][key]['actual'])<1.e-9)
  c.insist(m['map10']>=(.30 if name==PANELS[0]else .63))
 summary={}
 for label,root,extensions in [('code/union_place',CODE_UNION,('.py','.md')),('registry/union_place',OUT,('.json','.npz'))]:
  for p in sorted(root.iterdir()):
   if not p.is_file()or p.suffix not in extensions or p.name=='DELIVERY.json':continue
   summary[label+'/'+p.name]=dict(size=p.stat().st_size,sha256=c.sha(p))
 j=OUT/'DELIVERY.json'
 size=sum(z['size']for z in summary.values())
 c.insist(size<100*2**20)
 c.write(j,dict(architecture='1.0',scope='Independent Prediction. Existing two post-2023 human identity-eligible development panels only.',
     rows=len(u.x['arm']),assay_support=1593,compatible=1353,decision=SELECT,axis=AX,previous=PRESS,semantic=PR,eligibility=ELIGIBILITY,
     api=AXIS_CODE,parameter=-.5,bytes=size,files=summary))
 c.stamp('sealed',len(summary),size,c.sha(j))
if __name__=='__main__':main()

