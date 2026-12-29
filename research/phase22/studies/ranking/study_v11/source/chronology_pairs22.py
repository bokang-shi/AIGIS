"""Report temporal-model peer effects without credit for missing positions."""
from chronology22 import *
from readout import Audit,paired
def flags(h,q,v):
    address=q[:,None].astype('i8')*P+v
    a,w=[(v>=0)&np.isin(address,s)for s in h.acc]
    pos=h.yes[q].clip(min=1)
    ap=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/pos
    return dict(map10=ap,a1=a[:,0].astype('f'),w1=w[:,0].astype('f'),
        a10=a.sum(1),w10=w.sum(1),hit10=a.any(1).astype('f'),recall10=a.sum(1)/pos)
def measure(h,q,a,b):
    ref=flags(h,q,a);test=flags(h,q,b);g=h.groups[q]
    result={}
    for label,mask in [('all',np.ones(len(q),bool)),('distant',h.sim[q]<.4),('low',h.sim[q]<.5),('close',h.sim[q]>=.6),
           ('outside',~np.isin(g,[2,7,27])),('mixed',h.mix[q]),('many',h.yes[q]>1)]:
        scores={}
        for k,x in ref.items():
            y=test[k]
            use=mask&(h.pos[q]if k in ('map10','hit10','recall10')else True)
            dx=y-x
            gain=paired(dx[use],g[use])
            gain.update(first=float(x[use].mean()),second=float(y[use].mean()),net=float(dx[use].sum()),
                    gained=float(dx[use].clip(min=0.).sum()),forfeited=float((-dx[use]).clip(min=0.).sum()))
            scores[k]=gain
        result[label]=scores
    return result
def compare(tag,start,end):
    m=menus();h=Audit()
    x=model(start,m);y=model(end,m);eq(x.q,y.q)
    assert x.ordered.keys()==y.ordered.keys()
    out={k:measure(h,x.q,v,y.ordered[k])for k,v in x.ordered.items()}
    for k,a in out.items():
        v=a['all'];d=v['map10']
        print(k,*[round(d[x],6)for x in ('first','second','delta','lo','hi','minusthree')],
           *[int(v[x]['net'])for x in ('a1','w1','a10','w10')],round(a['distant']['map10']['delta'],6))
    receipt=[x.cards['source'],y.cards['source']]
    report(STUDY/'paired'/(tag+'.json'),dict(source=sha(Path(__file__)),reader=sha(HERE/'chronology22.py'),bank=BANK,
      studies=[start,end],predictions=receipt,nominees=out))
if __name__=='__main__':
    z=argparse.ArgumentParser();z.add_argument('name');z.add_argument('left');z.add_argument('right')
    a=z.parse_args();compare(a.name,a.left,a.right)
