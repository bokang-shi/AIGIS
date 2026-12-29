"""Paired ROC and matched within-molecule concordance for absolute scores."""
from preference_unary22 import *
from isomer_compare22 import links
from readout import Audit,paired
from scipy.stats import norm
def auc(v,y):
    yes=v[y];no=v[~y]
    a=np.sort(yes);b=np.sort(no)
    h=.5*(np.searchsorted(b,yes,'left')+np.searchsorted(b,yes,'right'))/len(b)
    k=1.-.5*(np.searchsorted(a,no,'left')+np.searchsorted(a,no,'right'))/len(a)
    score=h.mean();assert abs(k.mean()-score)<1.e-9
    grad=np.empty(len(v));grad[y]=(h-score)*len(y)/len(a);grad[~y]=(k-score)*len(y)/len(b)
    return score,grad
def grade(h,p,d,labels,mask):
    idx=mask[d.keys//P]
    y=np.isin(d.keys[idx],h.acc[0])
    group=h.groups[d.keys[idx]//P]
    within=mask[p.q]
    q,loc,n=np.unique(p.q[within],return_counts=True,return_inverse=True)
    def scores(v):
        area,influence=auc(v[idx],y)
        c=np.sign(v[p.left[within]]-v[p.right[within]])
        return area,influence,np.bincount(loc,weights=.5+.5*c)/n
    old,delta,prev=scores(labels['blend'])
    out={}
    for k,v in labels.items():
        a,g,z=scores(v)
        out[k]=dict(auc=a,within=z.mean(),auc_delta=paired(a-old+g-delta,group),
              within_delta=paired(z-prev,h.groups[q]))
    return dict(positive=int(y.sum()),weak=int((~y).sum()),mixed=len(q),pairs=int(within.sum()),
         groups=len(np.unique(group)),scores=out)
def read_study(tag):
    p=DEST/(tag+'.json');meta=file(p);check(HERE/'preference_unary22.py',meta['implementation'])
    check(HERE/'preference_gate22.py',meta['pairs'])
    z=read(check(p.with_suffix('.npz'),meta['packet']))
    assert sig(z['logit'])==meta['score']
    d=questions();eq(d.keys,z['keys']);assert meta['address']==d.doc
    h=Audit();r=links(h,d)
    arm={k:v for k,v in zip(z['arms'],z['logit'].T)}
    groups=h.groups
    screens=dict(all=np.ones(FULL,bool),mixed=h.mix,distant=h.sim<.4,near=h.sim>=.6,
        rest=~np.isin(groups,[7,10,20,21,33]),absent=~np.isin(groups,[21]))
    for k in range(4):screens['role'+str(k)]=h.fold==k
    summary={};focal=['common','response_strict','blend','graph__common__chosen3','cp__common__chosen3',
              'graph__common__any3','ind__common__chosen3','joint__common__chosen3','ind__common__any3']
    for k,sample in screens.items():
        records=arm if k in ('all','mixed')else {k:arm[k]for k in focal}
        res=grade(h,r,d,records,sample)
        summary[k]=res
        items=res['scores']
        if k=='all':
            for key in focal:print(k,key,round(items[key]['auc'],6),round(items[key]['within'],6))
        if k in ('all','mixed','distant','near','rest'):
            for metric in ('auc','within'):
                print(k,metric,[(str(a),round(b[metric],6))for a,b in sorted(items.items(),key=lambda x:-x[1][metric])[:3]])
    report(DEST/(tag+'_summary.json'),dict(script=sha(Path(__file__)),issuer=sha(p),bank=BANK,probe=OBS,summary=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+')
    for tag in p.parse_args().tags:read_study(tag)
