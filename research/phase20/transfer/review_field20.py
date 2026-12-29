"""Historical 2025 development data after every prediction has been sealed."""
from issue_field20 import *
import cxreport19 as grade
import csv
PARENT='c8fca3d0ebc89436f7f6ba59d8a909a222ea43e4b06b291ea3495835322b7afe'
ENDPOINT='468d4aa378e6f8f500ceb3091d15917f71e7bbeb06d5e4d06270c2ae4463319f'
ROOT=DST/'report'
def verified():
 f=DST/'issued.json';note=read(f)
 assert not note['outcomes_2025']and note['source']==io.sha(HERE/'issue_field20.py')
 assert note['models']==io.sha(DST/'trained.json')and note['config']==provenance() and note['guarded']==GUARDED
 m,_=load()
 assert note['queries']==io.sig(m.row[FIRST:])
 def decode1(name,field):
  with np.load(io.verified(DST/name,note[field]))as b:return dict(b)
 orders=decode1('decisions.npz','orders');offers=decode1('nominees.npz','nominees')
 assert len(note['arms'])==36 and set(STUDY)<=set(offers) and set(offers)<=set(orders)
 old=read_prior(m)
 for k,x in old.items():io.equal(x,orders['reference__'+k],k)
 for k,x in orders.items():
  assert x.shape==(AFTER,10)and np.all(np.diff(np.sort(x,1),axis=1)>0)
  if not k.startswith(('reference__','integrated__')):
   assert (x[:,:,None]==offers[k.split('__')[0]][:,None]).any(-1).all()
  else:
   b=m.exclude[FIRST:]
   io.equal(x[b],old['base'][b],'fallback')
 # The separate signed release reader checks 2025 dates, origin IDs, all published
 # reports, membership and component assignments. No candidate uses these outcomes.
 c=cfg();c.output=HIST/'supported_a';c.models=OLDER/'models/transfer/supported_a'
 z=grade.evidence(c,PARENT)
 assert z.address==ENDPOINT and z.n==AFTER and len(z.contrasts)==1193
 io.equal(m.groups[FIRST:],z.group,'component assignment')
 io.equal(m.exclude[FIRST:],z.veto,'exclusion')
 return z,note,orders,offers
def table(file,items):
 assert items and all(set(r)==set(items[0])for r in items)
 with file.open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,delimiter='\t',fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def frame(x,order):
 return grade.score(x,order)
def record(k,b,allrows):
 take=np.ones(z.n,bool)if allrows else ~z.veto
 pos=take&z.positive
 plan=take[z.q]
 real=plan&z.y
 negative=plan&~z.y
 contrast=take[z.q[z.contrasts[:,0]]]
 v=NS(ap=b.ap[pos],r=b.ranks,hit=b.hit)
 first=b.ranks==1
 ap=b.ap[pos].mean()
 hits=np.bincount(z.q[real&b.hit],minlength=z.n)[pos]
 row=dict(scope='full'if allrows else 'eligible',method=k,molecules=int(take.sum()),positive=int(pos.sum()),
           groups=len(np.unique(z.group[pos])),map10=ap,hit1=(first&real).sum()/pos.sum(),hit10=(hits>0).mean(),
           recall=(hits/z.count[pos]).mean(),active=int((b.hit&real).sum()),weak=int((b.hit&negative).sum()),
           first_active=int((first&real).sum()),first_weak=int((first&negative).sum()),all_active=int(real.sum()),
           all_weak=int(negative.sum()),preference=b.preference[contrast].mean(),pairs=int(contrast.sum()))
 return row
def effect(k,base,entire):
 a=studies[k];b=studies[base]
 take=np.ones(z.n,bool)if entire else ~z.veto
 pos=take&z.positive;index=take[z.q];act=index&z.y;weak=index&~z.y
 x=a.ap-b.ap
 d=grade.interval(z.group[pos],x[pos])
 q=take[z.q[z.contrasts[:,0]]]
 pre=grade.interval(z.group[z.q[z.contrasts[q,0]]],a.preference[q]-b.preference[q])
 posdiff=a.hit.astype('i4')-b.hit
 d.update(method=k,base=base,scope='full'if entire else 'eligible',
    new_active=int(((posdiff>0)&act).sum()),lost_active=int(((posdiff<0)&act).sum()),
    new_weak=int(((posdiff>0)&weak).sum()),lost_weak=int(((posdiff<0)&weak).sum()),
    active_first=int(((a.ranks==1)&act).sum()-((b.ranks==1)&act).sum()),
    weak_first=int(((a.ranks==1)&weak).sum()-((b.ranks==1)&weak).sum()),
    pref=pre['delta'],pref_lo=pre['lo'],pref_hi=pre['hi'],
    nonlead=int((a.order[take,0]!=b.order[take,0]).sum()),better=int((x[pos]>1.e-11).sum()),worse=int((x[pos]<-1.e-11).sum()))
 return d
def strata(key,board):
 s=studies[key];safe=~z.veto[z.q]
 hit=(board[z.q]==z.t[:,None]).any(1)
 output=[]
 groups={'all':np.ones(len(hit),bool),'no_update':~z.recent,'updated':z.recent,'support100':z.history<=100,
     'from101':(z.history>100)&(z.history<=500),'over500':z.history>500,'one_active':z.count[z.q]==1,'multiple':z.count[z.q]>1}
 for name,g in groups.items():
  ac=safe&z.y&g;wk=safe&~z.y&g
  output.append(dict(method=key,stratum=name,active=ac.sum(),weak=wk.sum(),offered_active=(ac&hit).sum(),
    offered_weak=(wk&hit).sum(),delivered_active=(ac&s.hit).sum(),delivered_weak=(wk&s.hit).sum(),
    first_active=(ac&(s.ranks==1)).sum(),first_weak=(wk&(s.ranks==1)).sum(),targets=len(np.unique(z.t[ac])),
    recovered_targets=len(np.unique(z.t[ac&s.hit]))))
 return output
def main():
 global z,studies
 z,note,orders,offers=verified();ROOT.mkdir(exist_ok=True,parents=True)
 table(ROOT/'training.tsv',list(note['arms'].values()))
 studies={k:frame(z,x)for k,x in orders.items()}
 checks={'base':.679884,'sequence':.682139,'calendar':.689108,'molecule_entry':.691868}
 for key,v in checks.items():
  s=studies['reference__'+key]
  assert abs(s.summary['map']-v)<.00000061,(key,s.summary['map'])
 summary=[];rows=[];cases=[];pieces=[]
 for k,b in studies.items():
  if k.startswith(('integrated__','reference__')):
   summary.append(record(k,b,True))
   if k!='reference__molecule_entry':cases.append((k,'reference__molecule_entry',True))
   if k.startswith('integrated__'):cases.append((k,'reference__calendar',True))
  if not k.startswith('integrated__'):summary.append(record(k,b,False))
  if k in offers:
   pieces.extend(strata(k,offers[k]))
   for old in ['positive','chemical','full','positive_graph','permuted','reference__molecule_entry']:
    if old!=k:cases.append((k,old,False))
 cases.extend([('segments','alternative',False),('full','scrambled',False),('full','past',False),('full','sham',False)])
 for seed in SEEDS:
  for left,right in [('full','permuted'),('full','chemical'),('positive_graph','positive'),('chemical','positive')]:
   cases.append((left+'__'+str(seed),right+'__'+str(seed),False))
 for args in dict.fromkeys(cases):rows.append(effect(*args))
 table(ROOT/'summary.tsv',summary);table(ROOT/'subgroups.tsv',pieces);table(ROOT/'effects.tsv',rows)
 io.note(ROOT/'protocol.json',dict(source=io.sha(Path(__file__)),issues=io.sha(DST/'issued.json'),old=GUARDED,
    review=PARENT,development=ENDPOINT,roles=STUDY,pairs=len(z.y),alerts=z.veto.sum(),
    heads='Restricted stand-alone and protected integration have different denominators.',
    primary='full vs chemical',conditional='full vs permuted',confirmatory=False))
 out=io.note(ROOT/'signed.json',{f.name:io.sha(f)for f in ROOT.iterdir() if f.name!='signed.json'})
 io.say('VERIFIED',len(summary),len(rows),out)
if __name__=='__main__':
 with threadpool_limits(1):main()
