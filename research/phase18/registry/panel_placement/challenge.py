"""Separate transfer of the strict list from direct-arm strength and loss of opportunity."""
from effects import *
from extend import source,material
EXT='8ca64977aa7dd22792076def99c05d8bcb641d3a873697567b5c701f15cf4690'
BANK_SHA='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
FLAG='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
STUDY='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
def safe_placement():
 j=item(pinned(SAVE/'extension.json',EXT))
 insist(j['inputs']==source())
 for tag in CASES:pinned(SAVE/(tag+'_extension.npz'),j['sets'][tag]['data'])
 return j
def strength(m):
 reg=read(pinned(A/'registry/date/deploy/common_training.npz',BANK_SHA),'tr','guard')
 tr=reg['tr'];insist(len(tr)==328497 and str(reg['guard'])==FLAG)
 allow=read(pinned(A/'evaluation/publication_guard18.npz',FLAG),'conservative_keep17')
 insist(allow['conservative_keep17'][tr].all())
 addr=read(pinned(A.parent/'phase17_2026-12-20/protein/study.npz',STUDY),'i','t')
 z=np.unique(np.column_stack((m.axes[addr['t'][tr]],addr['i'][tr])),axis=0)
 counts=np.bincount(z[:,0],minlength=N)
 same(counts>0,m.known)
 insist(len(z)==288729 and sum((counts>0)&(counts<=10))==557)
 return counts
def impact(r,t,m,count,base,z,orders,scores,w):
 x=scores['original'];good=t.pos;weak=t.weak
 sparse=(count[t.t]<=10)&(count[t.t]>0)
 valid=m.compatible[t.t]
 groups={'eligible':valid,'outside':~valid,'sparse':sparse,'regular':~sparse}
 any_scarce=np.bincount(t.q[sparse&good],minlength=len(base))>0
 summary={}
 for k,current in orders.items():
  stats=scores[k]
  def by_pair(sub):
   hit=good&sub;neg=weak&sub
   return dict(active=int(stats.active[hit].sum()),weak=int(stats.weak[neg].sum()),total=int(hit.sum()),weak_total=int(neg.sum()),
    gain=int((stats.active&~x.active&hit).sum()),loss=int((~stats.active&x.active&hit).sum()),
    weak_gain=int((stats.weak&~x.weak&neg).sum()),weak_loss=int((~stats.weak&x.weak&neg).sum()))
  sub={'ten_supported':m.known[base].all(1),'mixed':~m.known[base].all(1),'multiple':t.n>1,'single':t.n==1,
       'low_support':any_scarce,'other':~any_scarce}
  def by_query(active):
   eligible=active&t.query
   return dict(n=int(eligible.sum()),before=float(x.ap[eligible].mean()),after=float(stats.ap[eligible].mean()),
    paired=r.interval((stats.ap-x.ap)*eligible,eligible,w),
    active=int(stats.active[active[t.q]].sum())-int(x.active[active[t.q]].sum()),
    weak=int(stats.weak[active[t.q]].sum())-int(x.weak[active[t.q]].sum()))
  before=(m.known[base]&~m.compatible[base]);after=m.known[current]&~m.compatible[current]
  common=(base[:,:,None]==current[:,None,:]).any(2)
  displaced=int((before&~common).sum())
  occ=dict(before=int(before.sum()),after=int(after.sum()),changed=int(((base!=current)&before).sum()),missing=displaced,
       new=int(after.sum()-before.sum()+displaced))
  summary[k]=dict(pairs={name:by_pair(mask)for name,mask in groups.items()},
    slices={name:by_query(mask)for name,mask in sub.items()if np.any(mask&t.query)},inaccessible=occ)
 return summary
def report(r,m,n,tag,j):
 b=material(m,tag)
 order=retrieve(tag,b);hist=j['sets'][tag]
 trial=hist['variants']+hist['diagnostic']
 y=r.evidence(r.surface(tag));t=r.truthrow(y,y.keep['all'])
 draws=r.bootstrap(y.group,1825),r.bootstrap(y.target_blocks,90189)
 alt={}
 with np.load(SAVE/(tag+'_extension.npz'),allow_pickle=False)as z:
  same(z['origin'],b.origin)
  if tag=='supported_late':
   # Restricted comparators are distinct diagnostic experiments. Never mix with protected portfolios.
   refs={'original':b.direct,'strict':z['strict_original'],'combined':z['strict_combined'],'response':z['strict_response']}
   row,values=observed(r,t,refs,draws)
   row['impact']=impact(r,t,m,n,b.direct,b,refs,values,draws[0])
   alt['body']=row
   stamp('restricted',[(k,round(v['map10'],7),v['active'],v['weak'])for k,v in row['metrics'].items()])
  for family in ORDERS:
   before=order[family]['original'];comb=order[family]['combined']
   bank={'original':before,'combined':comb}
   for k in trial:
    v=z[family+'__'+k];bank[k]=v
    mask=m.known if k in hist['diagnostic']else m.compatible
    same(v[~mask[before]],before[~mask[before]]);same(m.known[v],m.known[before]);valid(v)
   row,values=observed(r,t,bank,draws)
   if tag=='offaxis':
    for h in values.values():
     same(h.ap,values['original'].ap);same(h.active,values['original'].active);same(h.weak,values['original'].weak)
   if tag=='supported_late':
    row['impact']=impact(r,t,m,n,before,b,bank,values,draws[0])
    for k in ('strict','temporal','strict_open','temporal_open','consensus','consensus_head'):
     a='strict'if k=='temporal'else ('strict_open'if k=='temporal_open'else ('strict'if k=='strict_open'else('temporal'if k.startswith('consensus')else'original')))
     row['effects'][k+'_vs_'+a]=r.compare(t,values[k],values[a],draws)
    for k in ['head','whole_head','temporal','consensus','temporal_open']:
     metric=values[k].r;gap=row['effects'][k+'_vs_original']
     stamp(family,k,'MAP',round(metric['map10'],6),'95%',tuple(round(gap['map'][i],6)for i in ('low','high')),
       'A,W',gap['active'],gap['weak'],'displaced',row['impact'][k]['inaccessible']['missing'])
   alt[family]=row
 p=SAVE/(tag+'_extended_metrics.json')
 write(p,dict(design=EXT,source=r.signature(y),population=t.summary,profiles=alt))
 return sha(p)
def main():
 j=safe_placement();r=authorize();m=tables();n=strength(m)
 evidence={tag:report(r,m,n,tag,j)for tag in CASES}
 q=SAVE/'extended_analysis.json'
 write(q,dict(lock=EXT,code=sha(Path(__file__)),results=evidence,history=STUDY,authority=BANK_SHA,veto=FLAG))
 stamp('secondary results',sha(q))
if __name__=='__main__':main()

