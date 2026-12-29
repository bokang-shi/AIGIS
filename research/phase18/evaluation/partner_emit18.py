"""Query-local weighted historical partner projections, no assessment input."""
from partner_read18 import *
from score18 import _pair_rank
MODEL=('dominant','historical','popular','untrained','positive','sequence','support','specific')
def checksums(path):
 c=sm.load(path)
 assert c['code']==sm.sha(H/'partner_emit18.py')
 assert c['inputs']['library']==sm.sha(H/'partner_service18.py')
 assert c['inputs']['input_reader']==sm.sha(H/'partner_read18.py')
 for k,v in c['orders'].items():assert sm.sha(path.parent/k)==v
 return c
def solve(name):
 obj,ids,v,slate,receipt=source(name)
 folder=OUT/name/'projection'
 folder.mkdir(parents=True,exist_ok=True)
 file=folder/'proof.json'
 if file.exists():
  z=checksums(file)
  assert z['inputs']==receipt
  marker(name,'already computed')
  return
 history={}
 for option in MODEL:
  path=folder/(option+'.npz')
  score=option not in ('untrained','sequence','support')
  order,weights=obj.project(ids,v,model=option,depth=32,width=56,budget=8,real=score)
  assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()
  assert not obj.direct[order].any()
  valid=np.array([2,0,len(ids)-1,2,11,98,665,401])
  one,units=obj.project(ids[valid],v[valid],model=option,depth=32,width=56,budget=8,real=score)
  sm.same(one,order[valid]);sm.same(units,weights[valid])
  sm.save(path,top=order,value=weights.astype('f2'),source=receipt['source'],bank=receipt['bank'],
       query_origin=slate['query_origin'],axis_sha256=sm.AXIS)
  history[path.name]=sm.sha(path)
  marker(name,option,path.stat().st_size)
  del order,weights;gc.collect()
 sm.dump(file,dict(code=sm.sha(H/'partner_emit18.py'),orders=history,inputs=receipt))
 checksums(file)

def read(s,inputs,arm):
 path=OUT/s.name/'projection'
 card=sm.load(path/'proof.json')
 assert card['inputs']==inputs and arm in MODEL
 assert card['code']==sm.sha(H/'partner_emit18.py')
 file=path/(arm+'.npz')
 assert card['orders'][file.name]==sm.sha(file)
 z=sm.read(file,'top','value','query_origin','axis_sha256','source','bank')
 sm.same(z['query_origin'],s.back)
 assert str(z['axis_sha256'])==sm.AXIS and str(z['bank'])==inputs['bank'] and str(z['source'])==s.source
 return z['top'],z['value'].astype('f')
def analyze(name):
 obj,ids,v,slate,receipt=source(name)
 s=verify(name,obj,slate,receipt)
 mask=s.scopes['held_only'];ref=_pair_rank(slate['ids'],s.q[mask],s.t[mask])
 lines=[]
 for option in MODEL:
  z,weights=read(s,receipt,option)
  row=diagnostic(s,z,ref,name,option)
  print(row['method'],'%.5f'%row['AP10'],*[row[k]for k in ('hits1','10_actives','10_weak','10_targets','10_outside12','10_outside160','32_actives','32_outside160')])
  lines.append(row)
 folder=OUT/name/'projection'
 tsv(folder/'assess.tsv',lines)
 sm.dump(folder/'assess.json',dict(code=sm.sha(H/'partner_emit18.py'),source=sm.sha(folder/'proof.json'),
      output=sm.sha(folder/'assess.tsv'),axis=sm.AXIS))
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('name',choices=tuple(SOURCES))
 args=parser.parse_args();solve(args.name);gc.collect();analyze(args.name)
