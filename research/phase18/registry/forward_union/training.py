"""Read only registered earlier events. No 2025 outcome, cohort or identity feature."""
from chronology import *
CHRON='f9eb3b75d0a78015299b3b6bf94f6b2400e6674fbd35fe173a14a977dd414ffb'
def schedule():
 proof=c.item(c.pinned(OUT/'chronology.json',CHRON));c.insist(proof['inputs']==history())
 return c.read(c.pinned(OUT/'chronology.npz',proof['data']),*proof['fields'])
def panel(tl,name,known):
 addresses=tl[name+'_address'];ix=tl[name+'_global_row']
 use=tl['train']&(tl['arm']==(name==PANELS[0]))
 select=np.flatnonzero(use);c.same(np.unique(ix),select)
 c.insist(((tl['first'][ix]==2024)&(tl['last'][ix]==2024)).all())
 p=source(name)
 # Redundant local enforcement binds dates, approved addresses and report
 # indices before any corresponding measured activity signs are projected.
 x=c.read(p,'q','t','first','last','report_pair','report_year','q_year_max','year')
 origin=tl['origin'][ix]
 c.same(x['q'][addresses],origin)
 for a in (x['year'][origin],x['q_year_max'][origin],x['first'][addresses],x['last'][addresses],
           x['report_year'][np.isin(x['report_pair'],addresses)]):c.insist((a==2024).all())
 target=x['t'][addresses].astype('i4')
 c.insist(np.all(known[target]==(name==PANELS[1])))
 q=np.searchsorted(select,ix)
 c.insist(len(np.unique(q.astype('i8')*20429+target))==len(addresses))
 with np.load(p,allow_pickle=False)as f:
  y=f['y'][addresses].astype('i1')
 c.insist(np.isin(y,[0,1]).all())
 a=np.bincount(q[y==1],minlength=len(select))
 return NS(name=name,ix=select,q=q,t=target,y=y,pairs=addresses,n=a,doc=tl['train_study'][select],group=tl['train_group'][select])
def loaded():
 tl=schedule()
 known=c.read(c.pinned(REG/'panel_placement/role_shift/aligned.npz',ALIGNED),'known')['known']
 return tl,[panel(tl,name,known)for name in PANELS]
def acts(proof):
 return dict(rows=int(len(proof.ix)),pairs=int(len(proof.q)),positive=int((proof.n>0).sum()),targets=int(np.unique(proof.t).size),
    active=int(proof.y.sum()),weak=int((proof.y==0).sum()),largest_study=int(np.unique(proof.doc,return_counts=True)[1].max()),
    top_support=int(np.unique(proof.t,return_counts=True)[1].max()),
    labels=c.digest(np.column_stack((proof.ix[proof.q],proof.t,proof.y)).astype('i4')))
def proof():
 tl,study=loaded()
 return dict(schedule=CHRON,code=c.sha(Path(__file__)),training={g.name:acts(g)for g in study})
def main():
 stats=proof();p=OUT/'earlier.json';c.write(p,stats)
 c.stamp(c.sha(p),stats)
if __name__=='__main__':main()

