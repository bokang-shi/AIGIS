"""Condensed retrospective evidence from immutable local partner receipts."""
from partner_freeze18 import *
import csv,argparse
from score18 import _save
def read(p):
 with p.open('r',newline='',encoding='utf8')as f:return list(csv.DictReader(f,delimiter='\t'))
def historical(path,name,mode):
 groups={}
 for row in read(path):
  if row['article_veto']!='True' or row['label'] not in ('both','reported','weak'):continue
  role='pairwise_unlinked'if row['scope']=='no_shared_domain'else'all'
  if mode=='domain' and role=='all':continue
  key=(row['head'],row['label'],role)
  v=groups.setdefault(key,dict(n=0,positive=0,edges=0,first=0,hits=0,pair_count=0,pairs_recovered=0,apsum=0.))
  v['n']+=1
  for col in tuple(v)[1:]:v[col]+=float(row[col])if col=='apsum'else int(row[col])
 out=[]
 for (head,label,role),v in groups.items():
  assert v['n']==4
  v.update(MAP=v['apsum']/v['positive'])
  out.append(dict(panel=name,fit=mode,head=head,label=label,scope=role,**v))
 return out
def compact(files,folder,route):
 dst=files.setdefault
 for name in ('scores','map','targets','dual','strict','depth','sign'):
  for row in read(folder/(name+'.tsv')):
   ref=row.get('reference');method=row.get('policy',row.get('method',''))
   scope=row.get('scope','')
   if name=='map':
    test=(scope=='all'and method=='coactive')or(ref=='incoming'and method in ('coactive','multiview','screened'))
    if not test:continue
   if name in ('targets','depth','sign'):
    if method not in ('coactive','multiview')or ref not in ('incoming',None) or scope not in ('all',''):continue
   if name=='dual' and (method!='coactive'or row['metric']!='both'or scope!='dual'):continue
   if name=='strict'and(scope!='cross_component_unseen'or method!='coactive'):continue
   dst(name,[]).append(dict(route=route,**row))
def collect(require=False):
 files={};depot={};modules={};other={}
 def verify(p,h=None):
  actual=sm.sha(p)
  assert not h or actual==h,(p,h,actual)
  if p.is_relative_to(OUT):depot[p.relative_to(OUT).as_posix()]=actual
  elif p.is_relative_to(H):modules[p.name]=actual
  else:other[p.relative_to(R).as_posix()]=actual
  return actual
 lock=audit()
 verify(LOCK,lock)
 for k in ('partner_record18.py','test_partner_policy18.py','partner_freeze18.py'):verify(H/k)
 for k,v in sm.load(LOCK)['modules'].items():verify(H/k,v)
 for k,v in sm.load(LOCK)['exploration'].items():verify(OUT/'prot0'/(k+'.tsv'),v)
 stages=[]
 for name in SOURCES:
  folder=OUT/name
  for k in ('ready.json','routing.json','single.json'):
   verify(folder/k)
  card=sm.load(folder/'ready.json')
  assert card['proof']['axis']==sm.AXIS and card['proof']['guard']==sm.GATE
  assert card['proof']['bank']==SOURCES[name]
  for k,v in card['files'].items():verify(folder/k,v)
  for k,path in [('bank',DATE/f'deploy/{name}.npz'),('presence',DATE/f'presence/{name}.npz'),
      ('reference',DATE/f'reference/{name}.npz'),('selection',DATE/f'deploy/{name}_training.npz')]:
   verify(path,card['proof'][k])
  info=sm.load(folder/'routing.json');ap=sm.load(folder/'single.json')
  assert info['fit']==sm.sha(folder/'ready.json') and info['bank']==SOURCES[name] and info['guard']==sm.GATE
  verify(folder/'routing.npz',info['sha256']);verify(folder/'single.tsv',ap['scores'])
  files.setdefault('historical',[]).extend(historical(folder/'historical.tsv',name,'original'))
  domain=folder/'domain'
  verify(domain/'ready.json')
  d=sm.load(domain/'ready.json')
  assert d['proof']==card['proof']and d['source']==info['fit'] and d['lock']==lock
  verify(H/'partner_domain18.py',d['code'])
  for k,v in d['files'].items():verify(domain/k,v)
  files['historical'].extend(historical(domain/'historical.tsv',name,'domain'))
  if (domain/'assessment.json').exists():
   verify(domain/'assessment.json')
   doc=sm.load(domain/'assessment.json')
   verify(H/'partner_domain_read18.py',doc['code'])
   verify(domain/'assessment.tsv',doc['sha'])
  for route in ('historical','exchange','keep','extended'):
   dest=folder/('extended'if route=='extended'else'base')/route
   f=dest/'receipt.json'
   if not f.exists():
    assert not require and name=='family1'and route=='extended'
    continue
   verify(f)
   r=sm.load(f);source=r['inputs']
   assert source['freeze']==lock and source['axis']==sm.AXIS and source['guard']==sm.GATE
   assert source['arm']==name and source['table']==sm.sha(folder/'routing.json')and source['source']==ap['inputs']
   assert r['policy']==route
   for k,v in source['code'].items():verify(H/k,v)
   for k,v in r['files'].items():verify(dest/k,v)
   compact(files,dest,route)
   stages.append(dict(panel=name,route=route,receipt=sm.sha(f),reference=r['reference'],
     changed=r['positions']['changed'],positions=r['positions']['positions']))
 files['summary']=stages
 outputs={}
 for k,rows in files.items():
  f=H/f'partner_{k}.tsv';_save(f,rows);outputs[f.name]=sm.sha(f)
 summary=H/'partner_sources.json'
 sm.dump(summary,dict(freeze=lock,guard=sm.GATE,axis=sm.AXIS,panels=list(SOURCES),modules=modules,storage=depot,dependencies=other,
   outputs=outputs,sections=len(stages)))
 print('Partner evidence',len(stages),'sections',len(depot),'artifacts',sm.sha(summary))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true')
 collect(p.parse_args().complete)
