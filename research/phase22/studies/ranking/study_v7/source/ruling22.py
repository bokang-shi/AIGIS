"""Evaluate the historical pair challenge and its controls on signed released forecasts."""
from dominance22 import characterize,lists
from exposure22 import *
from readout import *
from conditional22 import histories,calculate
from types import SimpleNamespace as NS
def owners():
    # Local contact edges represent distinct library-specific chemical owners.
    v=np.arange(N,dtype='i4')+N
    for k in range(4):
        d=read(check(MID/f'joint/ballot/edges{k}.npz'),'q','owners')
        v[d['q']]=d['owners']
    return v
def material():
    f=roster();x=starts();book=lists();owners0=owners()
    m=dict()
    for name in ('base','gain','rank','sign'):
        a=book[name].copy();a[~f['safe']]=x['base'][:N][~f['safe']]
        m[name]=a
    idx,w=bags()
    return NS(book=m,start=x,safe=f['safe'],idx=idx,weights=w,owners=owners0,region=f['fold'])
def hist(mask):
    r=read(check(EARLY/'completion/episodes.npz',EPISODES),'i','t','y','eligible')
    return histories(r['i'],r['eligible'][r['t']],r['y'],mask,P)
def policy(x,H,key,**kw):
    options={} if key=='ind'else dict(owners=x.owners,region=x.region,neighbors=x.idx)
    return calculate(x.start[key][:N],**x.book,allowed=x.safe,history=H,**options,**kw)
def tab(h,key,ver,delta,withhold=None):
    out=delta.orders.copy()
    if withhold is not None:out[withhold]=h.starts[key][:N][withhold]
    result=characterize(h,key,out)
    result['hash']=sig(out)
    print(key,ver,'MAP',round(result['map10'],7),'changed',int(result['changed']),
          'net',*(int(result['net_'+s])for s in ('a1','w1','a10','w10')),
          'remaining',result['without_target_groups'][:4],flush=True)
    return result
def main():
    h=Audit();x=material()
    cards={};saved={}
    z=episodes()
    for version in ['inclusive','archival','disjoint','series']:
        mask=z[version]
        H=hist(mask)
        for key in ['ind','joint']:
            result=policy(x,H,key)
            tag=version+'_'+key
            cards[tag]=tab(h,key,version,result)
            suspect=z['query_alias'][:N]
            cards[tag]['overlap']=int((result.changed&suspect).sum())
            for name,a in vars(result).items():saved[tag+'__'+name]=a
    output=OUT/'certification'
    npz(output/'served.npz',**saved)
    rec=dict(summaries=cards,code={k:sha(HERE/k)for k in ['conditional22.py','ruling22.py','vault.py','readout.py','exposure22.py','dominance22.py']},
           inputs=dict(orders=INDEP,alias=sha(FOLDER/'eligibility.json'),signed=EPISODES),forecasts=sha(output/'served.npz'))
    report(output/'served.json',rec)
if __name__=='__main__':main()
