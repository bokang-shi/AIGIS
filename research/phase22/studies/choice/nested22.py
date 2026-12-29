"""Strict two-level held-screen transport of contrast errors.

Within an outer split remove even unlabelled training examples in the held
scaffold closure. Vary neighbourhood size, degree of pooling, matching and
local loss on the other arms. Select an operating point or aggregate the
top ten *inside* this omission. Use neither competitor in these decisions.
"""
import numpy as np
import json,time,os
from pathlib import Path
from six19 import load,cut,sha,save,weights,totals,source_controls,DESC
from review19 import contrast,KEYS,table,view
from transport22 import axes,chemistry,STAMP
from scipy.special import expit
from scipy.sparse import csr_matrix
ROOT=Path(os.environ['XXII'])/'results/choice/nested_a'

def evidence(d,z,l,r,q,ch,arm,outer,query):
    # Independent forecast for each receiving molecule. Do not normalise or
    # learn thresholds on the set of receiving molecules or their receptors.
    src=cut(d,arm);t=src.test
    allowed=(d.doc!=outer)&(d.doc!=arm)&~np.isin(d.scaffold,np.unique(d.scaffold[(d.doc==arm)|(d.doc==outer)]))
    i=src.i[allowed[src.i]]
    pair=allowed[src.a]&allowed[src.b]
    first,second=src.a[pair],src.b[pair]
    assert not np.intersect1d(d.identity[query],d.identity[i]).size
    assert not np.intersect1d(d.identity[d.doc==outer],d.identity[i]).size
    assert not np.intersect1d(d.scaffold[query],d.scaffold[np.r_[i,first,second]]).size
    test,g=np.unique(q[query],return_inverse=True);g=g.ravel()
    end=d.ep[t[0]];nt=len(z['t']);banks={}
    for donor in sorted(set(d.doc[i])):
        idx=i[d.doc[i]==donor];a=first[d.doc[first]==donor];b=second[d.doc[first]==donor]
        base,group=np.unique(q[idx],return_inverse=True);group=group.ravel()
        assert np.isin(q[np.r_[a,b]],base).all()
        m=len(base);sim=ch[np.ix_(test,base)]
        # Exact threshold includes all ties. Smooth and sparse kernels.
        kern={}
        for width,rate,ref in [(4,27,.47),(16,21,.42),(48,16,.39),(140,10,.34)]:
            k=min(width,m)
            cutoff=np.partition(sim,-k,axis=1)[:,-k]
            kern[width]=np.exp(rate*(sim-ref))*(sim>=cutoff[:,None])
        def at(a,w):return np.searchsorted(base,q[a])*nt+w[a]
        def avg(ids,gradient,weight):
            return np.bincount(ids,weights=gradient,minlength=m*nt).reshape(m,nt).astype('f')/np.maximum(1,weight)
        loc=np.r_[at(idx,l),at(idx,r)]
        cnt=np.bincount(loc,minlength=m*nt).reshape(m,nt).astype('f')
        left=(d.label[idx]>0);score=d.margin_ordinary[idx]
        evidence={}
        for name,mult,scale in [('post',1.25,1.),('edge',2.7,1.),('vote',0.,1.)]:
            grad=left-expit(score*mult)
            evidence[name]=(avg(loc,np.r_[grad,-grad],cnt),.25*(cnt>0))
        rev=np.r_[at(a,l),at(a,r),at(b,l),at(b,r)]
        counts=np.bincount(rev,minlength=m*nt).reshape(m,nt).astype('f')
        for name,mult in [('pair',1.35),('hard',3.),('reverse',0.)]:
            grad=expit(-mult*(d.margin_ordinary[a]-d.margin_ordinary[b]))
            evidence[name]=(avg(rev,np.r_[grad,-grad,-grad,grad],counts),.24*(counts>0))
        keep=np.unique(np.r_[l[idx],r[idx],l[a],r[a]])
        pos=np.full(nt,len(keep),'i4');pos[keep]=np.arange(len(keep))
        L,R=pos[l[query]],pos[r[query]]
        def gather(matrix):
            v=np.pad(matrix,((0,0),(0,1)),constant_values=0)
            return v[g,L],v[g,R]
        for width,s in kern.items():
            for mode,(val,prec) in evidence.items():
                A=s@val[:,keep];B=s@prec[:,keep].astype('f')
                for reg in [.3,2.]:
                    u=A/(B+reg);v=B/(B+reg)
                    x1,x2=gather(u);dx=x1-x2
                    w1,w2=gather(v);den=w1+w2
                    for h in ['all','same']:
                        weight=1. if d.ep[idx[0]]==end else (.50 if h=='all' else 0.)
                        key=(mode,width,reg,h)
                        if key not in banks:banks[key]=np.zeros((2,len(query)),'f')
                        banks[key][0]+=weight*dx
                        banks[key][1]+=weight*den
    return {k:v[0]/(.8+v[1]) for k,v in banks.items()}

def stream(fields,d,ii,what):
    historic=d.margin_ordinary if what=='choice' else d.pool_contrast_standard_addition
    yield 'fixed',historic[ii]
    for (name,w,reg,h),value in fields.items():
        if what=='choice' and name not in ('post','edge','vote','pair'):continue
        if what=='order' and name not in ('pair','hard','reverse','edge'):continue
        for amp in [.36,.95,1.8,3.,5.]:
            yield f'{name}_{w}_{reg}_{h}_{amp}',historic[ii]+amp*value

def inner(d,z,q,l,r,ch,outer):
    tr=cut(d,outer);scores={k:{} for k in KEYS[:2]}
    for arm in range(1,7):
        if arm==outer:continue
        i=tr.i[d.doc[tr.i]==arm]
        a=tr.a[d.doc[tr.a]==arm];b=tr.b[d.doc[tr.a]==arm]
        jj=np.unique(np.r_[i,a,b])
        if not len(jj):continue
        fields=evidence(d,z,l,r,q,ch,arm,outer,jj)
        for metric in scores:
            if metric=='choice':
                if not len(i):continue
                w=weights(d,i);x=np.searchsorted(jj,i);y=d.label[i]
            else:
                if not len(a):continue
                w=weights(d,a,True);x=np.searchsorted(jj,a);y=np.searchsorted(jj,b)
            for name,s in stream(fields,d,jj,metric):
                margin=s[x]*y if metric=='choice' else s[x]-s[y]
                acc=float(.5+.5*(w@np.sign(margin)))
                scores[metric].setdefault(name,[]).append(acc)
        del fields
    return scores

def work(d,z,q,l,r,ch,outer):
    t=time.time();code=sha(Path(__file__))
    dest=ROOT/f'{outer}.npz';log=dest.with_suffix('.json')
    if not log.exists():
        scores=inner(d,z,q,l,r,ch,outer)
        jj=cut(d,outer).test
        fields=evidence(d,z,l,r,q,ch,outer,outer,jj)
        fit={};rank={};pred={}
        for metric,models in scores.items():
            s={k:np.array(v)-np.array(models['fixed']) for k,v in models.items()}
            rank[metric]={}
            for vote,fun in [('mean',lambda v:v.mean()),('stable',lambda v:v.mean()-.35*v.std())]:
                order=sorted(s,key=lambda k:-fun(s[k]))
                rank[metric][vote]=order[:12]
                fit[metric+'_'+vote]=[order[0]]
                fit[metric+'_'+vote+'_12']=order[:12]
            # The fixed consensus asks whether independent types of donor
            # evidence retain signal across two different length scales.
            names=['pair','hard'] if metric=='order' else ['post','edge']
            agree=['all','same'] if metric=='order' else ['all']
            fit[metric+'_wide']=[f'{u}_{w}_{reg}_{h}_{a}' for u in names for w in [4,16]
                             for reg in [.3,2.] for h in agree for a in [1.8,3.]]
            if metric=='order':fit['order_early']=['pair_16_0.3_all_1.8','pair_16_2.0_all_1.8']
            cache=dict(stream(fields,d,jj,metric))
            for k,nn in fit.items():
                if k.startswith(metric+'_'):pred[k]=np.mean([cache[name] for name in nn],axis=0,dtype='d')
            del cache
        # Refit the selected correction on the five eligible donor screens
        # before scoring the omitted arm. Save all development alternatives
        # as a separately labelled upper table for exploratory evaluation.
        extra={name+'_'+k:s for name in scores for k,s in stream(fields,d,jj,name)}
        save(dest,idx=jj,**pred)
        alt=dest.with_name('candidates_'+dest.name)
        save(alt,**extra)
        rec=dict(source=DESC,axes=STAMP,code=code,sha=sha(dest),extra=sha(alt),fit=fit,scores=scores,elapsed=time.time()-t)
        log.write_text(json.dumps(rec,sort_keys=True,indent=1))
    stamp=json.loads(log.read_text())
    assert stamp['sha']==sha(dest) and stamp['code']==code
    print('FOLD',outer,round(stamp['elapsed'],1),stamp['fit']['order_mean'],stamp['fit']['choice_mean'],flush=True)
    return dest

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    d=load();z,q,l,r=axes(d);ch=chemistry(z,0)
    paths=[work(d,z,q,l,r,ch,a) for a in range(1,7)]
    output={};search={}
    for a,p in enumerate(paths,1):
        j=cut(d,a).test
        alt=p.with_name('candidates_'+p.name)
        assert sha(alt)==json.loads(p.with_suffix('.json').read_text())['extra']
        for f,recs in [(p,output),(alt,search)]:
            with np.load(f) as pack:
                for name in pack.files:
                    if name=='idx':continue
                    if name not in recs:recs[name]=np.full(len(d.doc),np.nan,'f8' if f==p else 'f')
                    recs[name][j]=pack[name]
    assert all(np.isfinite(v).all() for collection in [search,output] for v in collection.values())
    grid=[dict(method=name,**dict(zip(KEYS,totals(d,s)))) for name,s in search.items()]
    table(ROOT/'search.tsv',grid)
    for k in KEYS:
        r=max(grid,key=lambda row:row[k])
        output['explore_'+r['method']]=search[r['method']]
    controls=source_controls(d);pool={**controls,**output}
    rows=[dict(method=k,**dict(zip(KEYS,totals(d,v)))) for k,v in pool.items()]
    for row in rows:print(row['method'],*[round(row[k],6) for k in KEYS])
    table(ROOT/'summary.tsv',rows)
    table(ROOT/'arms.tsv',[dict(arm=a,**t) for a in range(1,7) for t in view(d,pool,d.doc==a)[0]])
    table(ROOT/'paired.tsv',[dict(method=k,**t) for k,s in output.items() for name in ['ordinary','BCP_exposure','PPB3','PPB4'] for t in contrast(d,s,controls[name],name)])
    save(ROOT/'predictions.npz',**output)
    (ROOT/'signed.json').write_text(json.dumps({p.name:sha(p) for p in ROOT.iterdir() if p.is_file() and p.name!='signed.json'},indent=1,sort_keys=True))
if __name__=='__main__':main()
