"""Estimate the change to a historical selectivity margin from other panels.
Scores are transferred separately for each donor screen. No unmeasured
target is a negative. Pair orientation is arbitrary and predictions are odd.
"""
import json, time, os, itertools
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from six19 import load,sha,save,DESC,cut,X,source_controls,totals
from review19 import table,view,contrast,KEYS

STAMP='e65e86b085fcc709dc24f173d8996ebacffd987bed9db28c02ca5f5d9c13694f'
ROOT=Path(os.environ['XXII'])/'results/choice/transport_a'
def axes(d):
    p=X/'inputs/choiceBCP/shape19.npz'
    assert sha(p)==STAMP
    with np.load(p,allow_pickle=False) as a:z={k:a[k] for k in a.files}
    q=z['query'];l,r=[np.searchsorted(z['t'],v) for v in (d.left,d.right)]
    assert np.array_equal(z['q'][q],d.sample) and np.array_equal(z['t'][l],d.left) and np.array_equal(z['t'][r],d.right)
    return z,q,l,r

def chemistry(z,seed):
    ch=[]
    for h in range(5):
        a=np.unpackbits(z['fp'][:,h],axis=1).astype('f')
        n=a.sum(1);s=a@a.T
        ch.append(s/np.maximum(n[None,:]+n[:,None]-s,1))
    u=(ch[0]+sum(ch)/5)*.5
    return u

def fit(d,z,q,l,r,ch,arm):
    data=cut(d,arm)
    j=data.test
    assert np.unique(d.ep[j]).size==1
    test,ex=np.unique(q[j],return_inverse=True);ex=ex.ravel()
    end=d.ep[j[0]];count=len(z['t']);rng=np.random.default_rng(19340+arm)
    # We predict over all 396 independently supplied candidates before gathering
    # the two requested target scores. Panel composition is unavailable.
    eye=np.eye(count,dtype='f')
    dose=.4*z['seq']+.3*z['esm']+.3*z['site']
    function=(z['family']+z['pathway']+z['mf'])/3
    def kernel(k):
        # Softmax on the protein prior, retaining a large direct component.
        off=np.exp(9*(k-k.max(1,keepdims=True)))
        off*=1-eye
        return off/off.sum(1,keepdims=True).clip(1.e-6)
    biology=kernel(.65*dose+.35*function)
    rel=kernel(z['site'])
    perm=rng.permutation(count)
    operations={'id':eye,'aligned':.55*eye+.45*biology,'site':.55*eye+.45*rel,
                'reassigned':.55*eye+.45*biology[perm][:,perm]}
    banks={}
    for donor in sorted(set(d.doc[data.i])):
        i=data.i[d.doc[data.i]==donor]
        assert len(i) and donor!=arm and len(np.unique(d.ep[i]))==1
        assert not np.intersect1d(d.scaffold[i],d.scaffold[j]).size
        assert not np.intersect1d(d.identity[i],d.identity[j]).size
        sources,row=np.unique(q[i],return_inverse=True);row=row.ravel()
        raw=ch[np.ix_(test,sources)];k=min(16,len(sources))
        knn=np.partition(raw,-k,axis=1)[:,-k]
        kernels={'constant':np.ones_like(raw),'local':np.exp(11.*(raw-.42)),
                 'narrow':np.exp(21.*(raw-.42))*(raw>=knn[:,None]),
                 'mutation':np.exp(11.*(raw[:,rng.permutation(len(sources))]-.42))}
        # A drug contributes one score equation, divided among its reported
        # contrasts. Alternative balance gives each observed target one vote.
        targets=np.r_[l[i],r[i]]
        n=len(sources);at=np.tile(row,2)
        key=at*count+targets
        mass=np.bincount(row)
        uses=np.bincount(key,minlength=n*count)[key]
        A=csr_matrix((np.ones(len(key),'f'),(at,targets)),shape=(n,count)).toarray()
        assert (A>0).sum()>0
        margin=d.margin_ordinary[i].astype('f');yy=(d.label[i]>0).astype('f')
        for objective in ['sign','posterior','border','calibration','reversal']:
            if objective=='reversal':
                mask=d.doc[data.a]==donor
                a,b=data.a[mask],data.b[mask]
                if not len(a):continue
                assert np.array_equal(l[a],l[b]) and np.array_equal(r[a],r[b])
                diff=d.margin_ordinary[a]-d.margin_ordinary[b]
                def at_key(m,t):return np.searchsorted(sources,q[m])*count+t[m]
                jj=np.r_[at_key(a,l),at_key(a,r),at_key(b,l),at_key(b,r)]
                assert jj.max()<n*count
                loss=expit(-1.35*diff)
                grad=np.bincount(jj,weights=np.r_[loss,-loss,-loss,loss],minlength=n*count)
                val=grad/np.maximum(1,np.bincount(jj,minlength=n*count))
                fisher=(np.bincount(jj,minlength=n*count)>0)*.24
            else:
                pr=expit(1.25*margin)
                if objective=='sign': pr=np.full_like(pr,.5)
                off=(yy-pr)
                if objective=='border':w=np.exp(-.95*abs(margin))
                elif objective=='calibration':w=1./mass[row]**.6
                else:w=1/np.sqrt(mass[row])
                wt=np.tile(w,2)/uses**.45
                val=np.bincount(key,weights=wt*np.r_[off,-off],minlength=n*count)
                fisher=np.bincount(key,weights=wt*np.tile(pr*(1-pr),2),minlength=n*count)
            val=val.reshape(n,count).astype('f');fisher=fisher.reshape(n,count).astype('f')
            keep=np.where((fisher>0).any(0))[0]
            if not len(keep):continue
            for distance,sim in kernels.items():
                if distance=='mutation' and objective not in ('posterior','reversal'):continue
                numerator=sim@val[:,keep];denominator=sim@fisher[:,keep]
                # Transfer gradients before inversion to stabilize low support.
                for kind,kern in operations.items():
                    if kind in ('site','reassigned') and objective not in ('posterior','reversal'):continue
                    K=np.ascontiguousarray(kern[:,keep].T,dtype='f')
                    for kreg in [1.0,8.0]:
                        u=(numerator@K)/(kreg+denominator@K)
                        v=(denominator@K)/(kreg+denominator@K)
                        for match in [True,False]:
                            if match and d.ep[i[0]]!=end:continue
                            importance=1 if d.ep[i[0]]==end else .45
                            k0='_'.join(map(str,(objective,distance,kind,int(kreg),'same' if match else 'mixed')))
                            if k0 not in banks:banks[k0]=np.zeros((2,len(j)),'f')
                            banks[k0][0]+=importance*(u[ex,l[j]]-u[ex,r[j]])
                            banks[k0][1]+=importance*(v[ex,l[j]]+v[ex,r[j]])
    return j,{k:rho[0]/(.8+rho[1]) for k,rho in banks.items()}

def review(d,fields,root):
    controls=source_controls(d)
    controls['exposure']=d.pool_contrast_standard_addition
    holds={};rows=[]
    def measure(k,s):
        a=totals(d,s)
        rows.append(dict(method=k,**dict(zip(KEYS,a))))
    for k,v in controls.items():measure(k,v)
    for name,errors in fields.items():
        for a in [.22,.58,1.25]:
            base='exposure' if name.startswith('reversal_') else 'ordinary'
            measure(name+'_'+str(a),controls[base]+a*errors)
    table(root/'search.tsv',rows)
    pool=[r for r in rows if r['method'] not in controls and 'mutation' not in r['method'] and 'reassigned' not in r['method']]
    winners=list(dict.fromkeys([max(pool,key=lambda x:x[k])['method'] for k in KEYS]+
        ['posterior_local_aligned_1_mixed_0.58','posterior_mutation_aligned_1_mixed_0.58',
         'posterior_local_reassigned_1_mixed_0.58','posterior_local_id_1_mixed_0.58','reversal_local_aligned_1_mixed_0.58']))
    scores=dict(controls)
    for name in winners:
        key,a=name.rsplit('_',1);base='exposure' if key.startswith('reversal_') else 'ordinary'
        scores[name]=controls[base]+float(a)*fields[key]
    summary=[dict(method=k,**dict(zip(KEYS,totals(d,s)))) for k,s in scores.items()]
    print('TOP',[(r['method'],*[round(r[k],6) for k in KEYS])for r in summary],flush=True)
    table(root/'summary.tsv',summary)
    table(root/'arms.tsv',[dict(arm=arm,**r) for arm in range(1,7) for r in view(d,scores,d.doc==arm)[0]])
    table(root/'paired.tsv',[dict(method=k,**r) for k in winners for name in ['ordinary','exposure','PPB3','PPB4'] for r in contrast(d,scores[k],scores[name],name)])
    save(root/'predictions.npz',**{k:scores[k] for k in winners})
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    d=load();z,q,l,r=axes(d);ch=chemistry(z,0);code=sha(Path(__file__))
    banks={};vis=np.zeros(len(d.doc),'i')
    for arm in range(1,7):
        f=ROOT/f'arm_{arm}.npz';meta=f.with_suffix('.json')
        if not meta.exists():
            t=time.time();j,vals=fit(d,z,q,l,r,ch,arm)
            save(f,idx=j,**vals)
            meta.write_text(json.dumps(dict(code=code,source=DESC,shape=STAMP,sha=sha(f),elapsed=time.time()-t),indent=1))
        h=json.loads(meta.read_text())
        assert h['code']==code and h['sha']==sha(f)
        with np.load(f) as zf:
            j=zf['idx'];assert np.array_equal(j,np.where(d.doc==arm)[0])
            vis[j]+=1
            for key in zf.files:
                if key=='idx':continue
                if key not in banks:banks[key]=np.full(len(vis),np.nan,'f')
                banks[key][j]=zf[key]
        print('ARM',arm,len(j),len(banks),round(h['elapsed'],2),flush=True)
    assert (vis==1).all() and all(np.isfinite(v).all() for v in banks.values())
    review(d,banks,ROOT)
    cert={f.name:sha(f) for f in ROOT.iterdir() if f.is_file() and f.name!='signed.json'}
    (ROOT/'signed.json').write_text(json.dumps(dict(code=code,files=cert),indent=1,sort_keys=True))
if __name__=='__main__':main()
