"""Consolidate role-preserving contrasts separately from the frozen broad model."""
from partner_record18 import *
from score18 import _save
def record(require=False):
 inputs=sm.load(H/'partner_sources.json')
 assert inputs['freeze']==audit()
 files={};links={};codes={}
 def check(p,h=None):
  got=sm.sha(p)
  assert not h or h==got,p
  if p.is_relative_to(H):codes[p.name]=got
  else:links[p.relative_to(OUT).as_posix()]=got
  return got
 for f in ('partner_vote_record18.py','partner_sources.json'):check(H/f)
 for name in SOURCES:
  folder=OUT/name/'domain'
  info=check(folder/'ready.json')
  assert info==inputs['storage'][name+'/domain/ready.json']
  for test in ('base','assessment'):
   rec=folder/(test+'.json');check(rec)
   d=sm.load(rec)
   if test=='base':
    for k,h in d['code'].items():check(H/k,h)
    assert d['inputs']['extra']==info
   else:
    check(H/'partner_domain_read18.py',d['code'])
    assert d['inputs']==info
   table=rec.with_suffix('.tsv')
   check(table,d['output'if test=='base'else'sha'])
   for row in read(table):
    if test=='assessment'and int(row['depth'])==10:files.setdefault('restricted',[]).append(row)
  for route in ('historical','keep','extended'):
   dest=folder/'vote'/route;f=dest/'ready.json'
   if not f.exists():
    assert not require and name=='family1'and route=='extended'
    continue
   check(f);r=sm.load(f)
   assert r['role']==route and r['inputs']['extra']==info and r['inputs']['inputs']['freeze']==audit()
   assert not r['params']['differences']
   for k,v in r['inputs']['code'].items():check(H/k,v)
   for k,v in r['inputs']['inputs']['code'].items():check(H/k,v)
   for k,v in r['output'].items():
    path=dest/k;check(path,v)
    key=path.stem
    if key not in ('scores','map','strict','sign','dual','coverage'):continue
    for row in read(path):
     test=row.get('policy',row.get('method',''));ref=row.get('reference','')
     if key=='map':
      if ref!='incoming'and row['scope']!='all':continue
      if ref!='incoming'and test not in ('disjoint','balanced'):continue
      if row['scope']!='all'and test not in ('disjoint','balanced'):continue
     if key=='dual'and(row['scope']!='dual'or row['metric']!='both'):continue
     if key=='sign'and(row['weight']!='study'or row['metric']!='AUROC'):continue
     if key=='strict'and row['scope']!='cross_component_unseen':continue
     files.setdefault(key,[]).append(dict(route=route,**row))
   files.setdefault('summary',[]).append(dict(panel=name,route=route,incoming=r['incoming'],receipt=sm.sha(f),
     changed=r['params']['check']['changed'],positions=r['params']['check']['displaced']))
 outputs={}
 for k,rows in files.items():
  path=H/f'partner_vote_{k}.tsv';_save(path,rows);outputs[path.name]=sm.sha(path)
 f=H/'partner_vote_sources.json'
 sm.dump(f,dict(axis=sm.AXIS,guard=sm.GATE,freeze=audit(),sections=len(files['summary']),
   outputs=outputs,storage=links,modules=codes))
 print('Role-protected partner evidence',len(files['summary']),'sections',sm.sha(f))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true')
 record(p.parse_args().complete)
