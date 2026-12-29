"""Read new series-aware Joint offers against the frozen benchmark and alternative leader."""
from series_decide22 import *
from readout import *
def evaluate(h,base,key,ref,proposed):
    anchors=h.starts[key][:N]
    eq(proposed[~h.roster['safe']],anchors[~h.roster['safe']])
    changes=np.flatnonzero((proposed!=base).any(1))
    new={k:v.copy()for k,v in ref.items()}
    for k,v in h.flags(proposed[changes],changes).items():new[k][changes]=v
    complete=h.summary(new)
    gain=new['map10']-ref['map10']
    either=h.pos;later=h.pos.copy();later[N:]=False
    rest=later&~np.isin(h.groups,[2,7,27])
    opp=(proposed[:,0]!=base[:,0])
    counts={k:int((new[k]-ref[k]).sum())for k in new if k[0]in 'aw'}
    return dict(total=complete,uncertainty=paired(gain[either],h.groups[either]),outside=paired(gain[rest],h.groups[rest]),
             count=counts,leaders=int(opp.sum()),moved=len(changes),folds=[gain[(h.fold==k)&later].mean()for k in range(4)])
def series():
    h=Audit();z=calibration();x=material();links=voters(x,z)
    manifest=file(GRIDS/'manifest.json')
    check(HERE/'series_decide22.py',manifest['source']);entries={};traffic={}
    ref=h.flags(np.vstack([z.ref,h.starts['joint'][N:]]))
    for key,graph in manifest['table'].items():
        p=check(GRIDS/(key+'.npz'),graph['hash'])
        peer=links[key][0];assert sig(peer)==graph['edges']
        j=peer[x.safe,:12];common=h.groups[j]==h.groups[:N][x.safe,None]
        overlap=(j[:,:,None]==x.idx[x.safe,None,:]).any(2)
        traffic[key]=dict(homology=common.mean(),dense=(common.sum(1)>=6).mean(),
                overlap=overlap.mean(),first=common[:,0].mean())
        orders=read(p)
        for label,value in orders.items():
            v=value^z.ref
            assert sig(v)==graph['forecasts'][label]
            entries[key+'__'+label]=evaluate(h,z.ref,'joint',ref,v)
    print('leaders')
    for key,v in sorted(entries.items(),key=lambda p:-p[1]['total']['map10'])[:12]:
        print(key,round(v['total']['map10'],7),v['moved'],*(v['count'][k]for k in ('a1','w1','a10','w10')),
              round(v['outside']['delta'],6))
    for key,d in traffic.items():print(key,*[round(v,3)for v in d.values()])
    report(GRIDS/'assess.json',dict(program=sha(Path(__file__)),issuer=sha(GRIDS/'manifest.json'),edges=traffic,performance=entries))
if __name__=='__main__':series()
