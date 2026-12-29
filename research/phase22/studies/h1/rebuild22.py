"""Independent reconstruction of the development H1 report and its concentration.

Only historical, signed development outputs are opened. No scoring-rule code
or existing readout functions are imported. Pairs never substitute for panels.
"""
from pathlib import Path
import os,hashlib,json,itertools
import numpy as np
import pandas as pd

Y=Path(os.environ['XIX'])
Z=Path(os.environ['XXII'])/'results/h1'
P=Path(os.environ['XX'])/'competition/response_a/public.npz'
C=Z/'signA'
OLD=Y/'results/competition/endpoints/verified.json'
OUT=Z/'auditA'
PIN='bcf3fc5cdc991c8de87436a3307fd1308f391d314dbcc3d26ac1f3e3bbe1d075'
SEALED='ee1c60646073a90049a4728492d909821c45584cf1d7664622e420498a7d50ec'
GRADED='896bff36a2122d0e866976b9c2240b92544a7f20cf5281556c3e6181f6ba99cd'
NAME='hybrid_certain_selective'
REF='risk14'
CHECK=['ppb3_max','ppb3_mean','ppb4_max','conplex',REF,'hybrid_certain_control',
       'hybrid_no_response_selective','hybrid_order_only_selective','hybrid_credible_selective',NAME]

def digest(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def packet(p,sha):
    assert digest(p)==sha,p
    return json.loads(p.read_bytes())

def inputs():
    assert len(CHECK)==len(set(CHECK))
    record=packet(OLD,PIN)['data']
    def asset(file):
        name,=[k for k in record if k.endswith('/'+file)]
        p=Y.parent/name
        assert digest(p)==record[name],name
        return p
    def vec(f,*keys):
        with np.load(asset(f+'.npz')) as z:return [z[k]for k in keys]
    ids=np.nonzero(vec('eligible_external','include')[0])[0]
    ref=pd.read_table(asset('axes.tsv'))
    reg=pd.read_table(asset('registry.tsv'))
    assert np.array_equal(ref.target,reg.target) and np.array_equal(ref.both,reg.shared)
    allowed=np.nonzero(reg.shared)[0]
    ax={int(s[6:]):k for k,s in enumerate(reg.target)}
    pos,cols,vocab=vec('truth','q','t','vocab')
    mapping=np.array([ax.get(int(s),-1)for s in vocab])
    gold=pd.DataFrame({'drug':pos,'target':mapping[cols]})
    gold=gold[gold.drug.isin(ids)&gold.target.isin(allowed)]
    gold['drug']=pd.Index(ids).get_indexer(gold.drug)
    assert not gold.duplicated().any()
    signed=pd.read_table(asset('public.tsv.gz'),usecols=['kind','endpoint','doc','q','t','y'])
    signed=signed[(signed.kind=='B')&(signed.endpoint!='EC50')&signed.q.isin(ids)&signed.t.isin(allowed)].copy()
    signed.q=pd.Index(ids).get_indexer(signed.q)
    conflict=signed.groupby(['q','t']).y.agg(['min','max'])
    bad=conflict[conflict['min']!=conflict['max']].index
    signed=signed[~pd.MultiIndex.from_frame(signed[['q','t']]).isin(bad)&(signed.doc>=0)].drop_duplicates()
    signed=signed.reset_index(drop=True)
    sc,pa=vec('input','sc','parent')
    sc=np.asarray([bytes(sc[i]) if sc[i] else b'A_'+bytes(pa[i]) for i in ids])
    orders={k:mapping[vec('shared_'+k,'rank')[0][ids,:10]]for k in CHECK[:3]}
    qi,con=vec('shared_conplex','q','top')
    assert set(pd.Index(ids).get_indexer(qi))==set(gold.drug)
    orders['conplex']=np.full((len(ids),10),-1,int)
    orders['conplex'][pd.Index(ids).get_indexer(qi)]=con[:,:10]
    orders[REF]=vec(REF,'order')[0].astype(int)
    rec=packet(C/'order.json',SEALED)
    assert rec['sha']==digest(C/'order.npz') and not rec['outcomes']
    assert rec['pins']['public.npz']==digest(P)
    with np.load(P)as z:
        np.testing.assert_array_equal(z['q'],ids)
        np.testing.assert_array_equal(np.flatnonzero(z['allowed']),allowed)
        clean=z['no_fp']
        np.testing.assert_array_equal(z['order'][:,z['names'].tolist().index(REF)],orders[REF])
    with np.load(C/'order.npz')as z:
        for k in CHECK[5:]:
            assert rec['base'][k]==REF
            order=orders[REF].copy()
            ix=z[k+'__rows']
            assert len(np.unique(ix))==len(ix) and min(ix)>=0 and max(ix)<len(ids)
            order[ix]=z[k]
            orders[k]=order
    for name,x in orders.items():
        y=x[x[:,0]>=0]
        assert x.shape==(107869,10) and len(y)==(80526 if name=='conplex'else 107869)
        assert (np.diff(np.sort(y),axis=1)>0).all() and np.isin(y,allowed).all()
        assert (x[x[:,0]<0]==-1).all()
    assert len(gold)==109324 and len(ids)==107869 and len(allowed)==2117 and len(signed)==52674
    return orders,signed,gold,clean,sc

def grading(orders,frame,gold,clean,sc):
    # Independent computation via sorted integer keys and cumulative gains.
    N=len(clean)
    counts=np.bincount(gold.drug,minlength=N)
    pos=counts>0
    truth=np.sort(gold.drug.to_numpy()*4096+gold.target.to_numpy())
    qs=frame.q.to_numpy()
    keys=qs*4096+frame.t.to_numpy()
    rank=[];global_scores={}
    nmatched={}
    for name,x in orders.items():
        flat=(np.arange(N)[:,None]*4096+x).ravel()
        found=np.searchsorted(truth,flat)
        hit=(np.take(truth,found,mode='clip')==flat).reshape(N,10)
        assert (x[pos]>=0).all()
        assert (hit.sum(1)<=counts).all()
        where=np.argsort(flat)
        idx=where[np.searchsorted(flat[where],keys).clip(max=len(flat)-1)]
        r=np.where(flat[idx]==keys,1+idx%10,11)
        r[x[qs,0]<0]=-1
        rank.append(r)
        ap=np.zeros(N)
        nr=np.zeros(N)
        for k in range(10):
            nr+=hit[:,k]
            ap+=hit[:,k]*nr/(k+1)
        global_scores[name]={'map10':ap/np.maximum(1,counts),'hit1':hit[:,0].astype(float),
            'recall':nr/np.maximum(1,counts),'found':nr}
        nmatched[name]=int(np.sum(r>=0))
    ranks=np.stack(rank,axis=1)
    mad=packet(C/'signed.json',GRADED)
    assert mad['prior']==SEALED
    for k,v in mad['tables'].items():assert digest(C/k)==v
    previous=pd.read_table(C/'overall.tsv').set_index('method')
    out=[]
    for mask,keep in [('positive',pos),('clean_no_fp',clean&pos),('flagged',~clean&pos)]:
        for name,values in global_scores.items():
            for key,val in values.items():
                x=val[keep];delta=x-global_scores[REF][key][keep]
                mean=x.mean() if key!='found'else x.sum()
                if mask=='positive':np.testing.assert_allclose(mean,previous.loc[name,key],atol=1e-10)
                out.append(dict(population=mask,n=len(x),method=name,metric=key,value=mean,
                        sum=float(x.sum()),group='scaffold',**contrast(delta,sc[keep],False)))
    return ranks,out,nmatched

def contrast(delta,g,permutation):
    levels,ix=np.unique(g,return_inverse=True)
    ix=ix.ravel()
    n=len(delta);k=len(levels);mu=delta.mean()
    counts=np.bincount(ix);totals=np.bincount(ix,weights=delta)
    var=np.sum((totals-mu*counts)**2)*k/max(1,k-1)/n**2
    leave=(delta.sum()-totals)/(n-counts) if k>1 else [np.nan]
    width=1.96*np.sqrt(var) if k>1 else np.nan
    exact=np.nan
    if permutation and 1<k<=16:
        signs=np.array(list(itertools.product([-1,1],repeat=k)))
        exact=np.mean(abs(signs@totals)>=abs(totals.sum())-1e-10)
    return dict(groups=k,delta=mu,low=mu-width,high=mu+width,sign_p=exact,equal_group=np.mean(totals/counts),
                leave_low=min(leave),leave_high=max(leave),improved=np.sum(delta>1e-10),
                impaired=np.sum(delta< -1e-10))

def kd(frame,ranks,clean,sc):
    sub=frame[frame.endpoint=='Kd']
    a=sub[sub.y==1];w=sub[sub.y==0]
    assert (len(a),len(w))==(1141,180)
    ledger={};parts=[]
    for key,subset in [('active_found',a),('weak_returned',w)]:
        mat=ranks[subset.index]
        ledger[key]=(subset.doc.to_numpy(),subset.q.to_numpy(),np.where(mat<0,np.nan,(mat<=10).astype(float)))
    for (q,doc),block in sub.groupby(['q','doc']):
        if block.y.nunique()!=2:continue
        left=ranks[block.index[block.y==1]]
        right=ranks[block.index[block.y==0]]
        assert (left>0).all() and (right>0).all()
        d=(right[None,:,:]-left[:,None,:]).reshape(-1,len(CHECK))
        flags=(left[:,None,:]<11).astype(int)+2*(right[None,:,:]<11)
        for col,name in enumerate(CHECK):
            k=flags[:,:,col].ravel()
            z=d[:,col]
            parts.append(dict(q=q,study=doc,method=name,n=len(z),preference=np.mean(z>0)+.5*np.mean(z==0),
                    active_only=int((k==1).sum()),weak_only=int((k==2).sum()),neither=int((k==0).sum()),
                    both=int((k==3).sum()),both_win=int(((k==3)&(z>0)).sum())))
    parts=pd.DataFrame(parts)
    panels=parts.pivot(index=['study','q'],columns='method',values='preference')[CHECK]
    base=parts[parts.method==NAME]
    assert len(panels)==29 and base.n.sum()==14657
    ledger['preference']=(*[panels.index.get_level_values(k).to_numpy()for k in ['study','q']],panels.to_numpy())
    studies=base.groupby('study').size().sort_values(ascending=False).index
    major=studies[:2].tolist()
    assert len(studies)==9
    expected=pd.read_table(C/'cohort.tsv')
    prev=expected[expected.endpoint=='Kd'].set_index(['metric','method'])
    out=[];comparisons=[];omit=[];detail=[]
    for key,(doc,qs,values)in ledger.items():
        for label,idx in [('primary',np.ones(len(doc),bool)),('clean_no_fp',clean[qs]),
                          ('omit_two_largest_panel_sources',~np.isin(doc,major))]:
            for i,name in enumerate(CHECK):
                valid=idx&np.isfinite(values[:,i])
                v=values[valid,i]
                if label=='primary':
                    if len(v)==len(doc):
                        np.testing.assert_allclose(v.mean(),prev.loc[(key,name),'value'],atol=1e-10)
                    else:assert (key,name)not in prev.index
                out.append(dict(metric=key,method=name,subset=label,total_rows=idx.sum(),available=len(v),
                    complete=len(v)==idx.sum(),sum=v.sum(),mean=v.mean(),
                    studies=len(np.unique(doc[valid])),scaffolds=len(np.unique(sc[qs[valid]])),
                    paper_mean=pd.Series(v).groupby(doc[valid]).mean().mean()))
                if len(v)!=idx.sum() or name==NAME:continue
                delta=(values[valid,-1]-v)*(-1 if key=='weak_returned' else 1)
                for cluster,g in [('document',doc[valid]),('scaffold',sc[qs[valid]])]:
                    comparisons.append(dict(metric=key,subset=label,method=NAME,opponent=name,n=len(v),
                        by=cluster,**contrast(delta,g,key=='preference')))
                if key=='preference' and label=='primary':
                    for pair in itertools.combinations(studies,2):
                        keep=~np.isin(doc[valid],pair)
                        omit.append(dict(first=int(pair[0]),second=int(pair[1]),largest_two=list(pair)==major,
                                     opponent=name,n=keep.sum(),mean=values[valid,-1][keep].mean(),
                                     baseline=v[keep].mean(),delta=delta[keep].mean()))
    for name,df in parts.groupby('method'):
        detail.append(dict(method=name,comparisons=df.n.sum(),panels=len(df),
                     panel_mean=df.preference.mean(),pair_weighted=np.average(df.preference,weights=df.n),
                     active_only=df.active_only.sum(),weak_only=df.weak_only.sum(),both=df.both.sum(),
                     ordered_correctly=df.both_win.sum(),neither=df.neither.sum(),
                     informative_panels=int((df.neither<df.n).sum()),
                     macro_both=np.nan if df.both.sum()==0 else (df[df.both>0].both_win/df[df.both>0].both).mean()))
    return {'metrics':out,'contrasts':comparisons,'drop_two':omit,'pair_audit':detail},major

def main():
    orders,frame,gold,clean,sc=inputs()
    print('LOADED',len(frame),len(gold),flush=True)
    ranks,overall,matches=grading(orders,frame,gold,clean,sc)
    outputs,major=kd(frame,ranks,clean,sc)
    outputs['retrieval']=overall
    OUT.mkdir(exist_ok=True,parents=True)
    files={}
    for name,rows in outputs.items():
        p=OUT/(name+'.tsv')
        pd.DataFrame(rows).to_csv(p,sep='\t',index=False,lineterminator='\n')
        files[p.name]=digest(p)
    (OUT/'verified.json').write_text(json.dumps(dict(data=PIN,issue=SEALED,grade=GRADED,
        code=digest(Path(__file__)),files=files,available_rows=matches,major=major,positive=len(gold),
        diagnostic=True,retrospective=True),indent=2)+'\n')
    print('PASS',len(outputs['metrics']),len(outputs['contrasts']),major)
if __name__=='__main__':main()
