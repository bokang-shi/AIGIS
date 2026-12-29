from discrimination import *
SIGNAL='a24e246cc027932e772279543c937d640ba5ee3eddf5edac1eafe493ce7bb7ce'
def main():
 z=c.item(c.pinned(OUT/'matched.json',SIGNAL));c.insist(z['analysis']==ANALYSIS)
 c.pinned(CODE/'discrimination.py',z['code'])
 m=c.item(c.pinned(OUT/'analysis.json',ANALYSIS));c.pinned(CODE/'analyze.py',m['script'])
 c.insist(m['source']==EVALUATION)
 u=verified();a=signed();models,meta=load()
 c.insist(len(models)==15 and len(a.raw)==71)
 for name in PANELS:
  j=population(a,name);c.insist(u['panels'][name]['receipts']==receipts(j))
  for key in (FIXED,REF,PRIMARY):
   c.insist(u['panels'][name]['results'][key]['order_sha']==c.digest(orders(a,j,key).astype('i2')))
 files={}
 for prefix,root,suffixes in [('code/forward_union',CODE,('.py','.md')),('registry/forward_union',OUT,('.npz','.txt','.json'))]:
  for f0 in sorted(root.iterdir()):
   if not f0.is_file()or f0.suffix not in suffixes or f0.name in ('DELIVERY.json','interpret.py','interpretation.json'):continue
   files[prefix+'/'+f0.name]=dict(size=f0.stat().st_size,sha256=c.sha(f0))
 total=sum(z['size']for z in files.values())
 c.insist(total<30*2**20)
 p=OUT/'DELIVERY.json'
 c.write(p,dict(scope='2024 development outcomes only. Forecasts applicable to 2025 chemistry and paper-disjoint development queries.',
        axis=AX,prior=RELEASE,roster=CHRON,model=MODELS,predictions=SEALED,screen=DEFAULT,
        assessed=EVALUATION,matched=SIGNAL,files=files,bytes=total))
 c.stamp('sealed',c.sha(p),len(files),total)
if __name__=='__main__':main()

