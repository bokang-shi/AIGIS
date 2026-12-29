"""Paired effects for the ligand–protein modules on common opportunities.

The 50 original probes contain up to five ten-target menus. Identical
receptors are collapsed before looking at activity. The conditioning set
is independent of each new model and shared exactly across all refits.
Effects are weighted equally by ligand and clustered by chemical group.
"""
from molecular_read22 import *
from itertools import combinations
def receptor_masks(h,q,ids):
    where=q[:,None].astype('i8')*P+ids
    permutation=np.argsort(ids,axis=1,kind='stable')
    ordered=take(ids,permutation)
    seen=np.ones_like(ids,bool);seen[:,1:]=np.diff(ordered,axis=1)!=0
    valid=take(seen,np.argsort(permutation,axis=1))
    active,weak=[np.isin(where,a)&valid for a in h.acc]
    pair=active[:,:,None]&weak[:,None,:]
    u,a,b=np.where(pair)
    return NS(row=u,left=a,right=b,query=q[u],active=ids[u,a],negative=ids[u,b])
def conditions(h,q,pairs):
    family=h.family[pairs.active];support=h.support[pairs.active]
    known=h.sim[pairs.query]
    all_=np.ones(len(family),bool)
    return dict(all=all_,novel=known<.40,close=known>=.60,
          low=np.isin(support,['1-5','6-25']),kinase=family=='Kinase',
          same_family=(family==h.family[pairs.negative]),distinct_family=(family!=h.family[pairs.negative]),
          single=h.yes[pairs.query]==1,multiple=h.yes[pairs.query]>1,
          broad=~np.isin(h.groups[pairs.query],[2,7,27]))
def conditional_rows(values,contacts):
    idx1=(contacts.row,contacts.left);idx2=(contacts.row,contacts.right)
    delta=values[idx1]-values[idx2]
    channels={key:delta[:,j]for j,key in enumerate(('report','positive','sign','potency'))}
    channels['signed_potency']=channels['sign']+.5*channels['potency']
    return {k:(a>0).astype('f')+.5*(a==0)for k,a in channels.items()}
def report_conditionals(h,tests,contacts,subset):
    first=list(tests)[0]
    results={}
    for name,ok in subset.items():
        if not ok.any():continue
        actual=contacts.query[ok];who=np.unique(actual)
        denom=np.bincount(actual)[who]
        def balance(v):return np.bincount(actual,weights=v[ok])[who]/denom
        report0={}
        for channel in tests[first]:
            data={arm:balance(x[channel])for arm,x in tests.items()}
            scores={arm:y.mean()for arm,y in data.items()}
            effects={arm:paired(data[first]-y,h.groups[who])for arm,y in data.items()if arm!=first}
            report0[channel]=dict(accuracy=scores,delta=effects)
        results[name]=dict(ligands=len(who),groups=len(np.unique(h.groups[who])),pairs=len(actual),scores=report0)
    return results
def direct(h,q,predictions):
    groups=h.groups[q]
    first=list(predictions)[0]
    flags={arm:{head:h.flags(order[:,:10],q)for head,order in sets.items()}for arm,sets in predictions.items()}
    out={}
    for head in flags[first]:
        cols={k:table[head]for k,table in flags.items()}
        out[head]={}
        for name,idx in [('all',np.ones(len(q),bool)),('distant',h.sim[q]<.4),('near',h.sim[q]>=.6),
              ('outside',~np.isin(groups,[2,7,27]))]:
            yes=idx&h.pos[q]
            moments={}
            for m in ['map10','a1','w1','a10','w10']:
                use=yes if m=='map10'else idx
                v={k:x[m][use]for k,x in cols.items()}
                moments[m]=dict(score={k:row.mean()for k,row in v.items()},delta={
                      k:paired(v[first]-row,groups[use])for k,row in v.items()if k!=first})
            out[head][name]=moments
    return out
def run(prefix,entries,label):
    h=Audit();open_=contact if prefix=='contact'else graph
    samples={};predictions={};info={}
    for j,(method,epoch)in enumerate(entries):
        x=open_(method,epoch)
        ids,scores=panel(x)
        if j==0:
            reference=ids;q=x.q
            pairs=receptor_masks(h,q,ids)
        eq(ids,reference);eq(q,x.q)
        samples[method]=conditional_rows(scores,pairs)
        info[method]=dict(checkpoint=x.weights,released=x.evaluation,stamp=x.stamp,epoch=epoch)
        predictions[method]=x.orders
    cases=conditions(h,q,pairs)
    accuracy=report_conditionals(h,samples,pairs,cases);performance=direct(h,q,predictions)
    for key in ('all','novel','close','low','kinase','broad'):
        if key not in accuracy:continue
        summary=accuracy[key]
        values=summary['scores']['sign']
        print(key,summary['ligands'],summary['pairs'],{k:round(float(v),5)for k,v in values['accuracy'].items()},
           {k:[round(float(d[f]),4)for f in ('delta','lo','hi')]for k,d in values['delta'].items()})
    report(MAIN/(label+'.json'),dict(script=sha(Path(__file__)),evaluator=sha(HERE/'molecular_read22.py'),
         methods=info,first=entries[0][0],kind=prefix,controls=sig(reference),receivers=sig(q),
         comparisons=accuracy,outputs=performance))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['graph','contact']);p.add_argument('label')
    p.add_argument('entries',nargs='+')
    args=p.parse_args()
    members=[(s.split(':')[0],int(s.split(':')[1]))for s in args.entries]
    run(args.mode,members,args.label)
