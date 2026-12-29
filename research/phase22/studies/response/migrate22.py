"""Test transfer of two-dose response beyond the 215 assayed proteins.

Compare receptor-specific transfer with a ligand intercept, permuted donor
rows, reassigned protein columns and removal of cavity representations.
The unlabelled 573 by 2,607 score bank sets common calibration constants.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from remix22 import load,controls,labels,centres,stamp,z,data,sha,write,say,HOME,PROJECTION,PANEL,PRIOR
from paired_dose22 import SEED,kernels,routes

def transfer(d,f,direct):
    j=d['targets']
    a=f.astype('d')
    c=a@a[j].T
    c=np.clip(c,0.,1.)
    if not direct:c[j,np.arange(len(j))]=0.
    # The proxy has full registration at the historical dose anchors.
    # Do not use standardisation or supports from any held assay.
    c=((c-.22)/.78).clip(0.,1.)
    support=expit(12.*(c.max(1)-.44))
    links=(c**6)
    links=links/links.sum(1,keepdims=True).clip(1.e-7)
    if direct:
        support[j]=1.
        links[j,:]=np.eye(len(j))
    return links,support

def prepare(d,dose):
    k,v,x=kernels(d)
    y=labels(d)
    n=len(d['mol'])
    ys={'native':y}
    for i in range(5):
        seq=np.random.default_rng(SEED+377+i).permutation(n)
        ys['scrambled'+str(i)]={a:b[seq]for a,b in y.items()}
    p={}
    for n0,y1 in ys.items():
        for key,pred in routes(k,v,x,np.arange(n),np.arange(n,len(x)),y1,SEED,1,False):
            if key in ('sim_first','sim_second','sim_quantile','sim_response'):
                p[n0,key]=pred.astype('f').astype('d')
    for k in ('sim_first','sim_second','sim_quantile','sim_response'):
        np.testing.assert_array_equal(p['native',k],dose[k])
    return p

def forecasts():
    ref,h,dose=load()
    d=data()
    p=prepare(d,dose)
    j=dose['targets']
    assert np.array_equal(j,d['targets']) and len(j)==215
    u,v,m=[ref[k]for k in ('choice','paired','moleculeV')]
    root=.70*z(u)+.30*z(h['ordinalN_Kd_Mean'])
    raw=.70*centres(v)+.30*centres(h['inverse_Ki_Mean'])
    top=np.sort(z(u)[:,j],axis=1)[:,-12:].mean(1,keepdims=True)
    chemical=expit(13.*(dose['maximum'][:,None]-.25))
    activation=expit(2.*(top-1.25))
    gate=(.2+.8*chemical)*(.35+.65*activation)
    broad=(.25+.75*chemical)*(.75+.25*activation)
    t=p['native','sim_first']
    response=centres(t)
    prior=raw[:,j]
    w=z(prior)
    base=raw.copy()
    base[:,j]+=broad*(response-.65*w)
    yield 'kernel_anchor',base
    for k in range(5):
        y0=raw.copy()
        y0[:,j]+=broad*(centres(p['scrambled'+str(k),'sim_first'])-.65*w)
        yield 'kernel_scrambled'+str(k),y0
    target_order=np.random.default_rng(SEED+171).permutation(len(j))
    for key,score in [('first',response),('intercept',response.mean(1,keepdims=True)),
                      ('permuted',response[:,target_order]),('zero',response*0.),
                      ('relative',response-response.mean(1,keepdims=True)),
                      ('ten',centres(p['native','sim_second'])),('mean',centres(p['native','sim_response'])),
                      ('threshold',centres(dose['sim_threshold'].astype('d'))),
                      ('order',centres(p['native','sim_quantile']))]:
        for which,g in [('gate',gate),('broad',broad),('all',np.ones_like(gate)),
                        ('activity',activation),('chemical',chemical)]:
            rank=raw.copy()
            rank[:,j]+=g*(score-.65*w)
            yield key+'_kernel_'+which,rank
    mobility=centres(m)
    # Single-dose response extended to the unprofiled subset. All target
    # maps share exactly the same anchor forecasts. Remove and reassign
    # columns on the remaining transfer edges to test alignment.
    for name in ['biology','sequence','no_cavity','decoy','average','reassigned']:
        a=(d['biology']if name=='reassigned'else d['sequence']if name=='average'else d[name])
        links,support=transfer(d,a,True)
        if name=='average':
            other,rate=transfer(d,d['biology'],True)
            links=.5*(links+other)
            support=.5*(support+rate)
        if name=='reassigned':
            links=links[:,target_order].copy()
            links[j,:]=np.eye(len(j))
        support=support[None,:]
        local=raw-prior.mean(1,keepdims=True)
        local=local/prior.std(1,keepdims=True).clip(1.e-4)
        share=links.T.copy()
        readings=response@share
        scalar=response.mean(1,keepdims=True)
        effect=broad*(readings-.65*local)*support
        effect[:,j]=base[:,j]-raw[:,j]
        # region rule includes the anchors directly, while outside rules
        # preserve the 215 historical values and alter only other proteins.
        kin=raw+effect
        yield 'lift_'+name,kin
        for branch,delta in [('positive',readings),('interaction',readings-scalar),
             ('intercept',scalar),('preference',(response-.65*w)@share),
             ('relative',z(t)@share),('change',centres(dose['sim_threshold'].astype('d'))@share)]:
            for gate_type,g in [('broad',broad),('fixed',np.ones_like(broad))]:
                forecast=base+support*g*delta
                forecast[:,j]=base[:,j]
                yield 'remote_'+branch+'_'+name+'_'+gate_type,forecast
        delta=centres(dose['sim_threshold'].astype('d'))@share
        for tag,q in [('broad',broad),('guard',gate)]:
            for root_name,location in [('query',root),('turn',mobility),('screen',raw)]:
                m0=location[:,j]
                diff=z(m0)@share
                for style,r in [('bias',delta),('adjust',readings)]:
                    out=location+.42*q*support*(r-diff)
                    yield 'exchange_'+root_name+'_'+tag+'_'+style+'_'+name,out
        for src,score in [('profile',z(t)),('kernel',response),('union',.55*response+.45*centres(dose['sim_inferred'].astype('d')))]:
            dx=(score@share)
            for scale,alpha in [('mild',.55),('main',1.),('high',1.6)]:
                yield 'step_'+src+'_'+scale+'_'+name,raw+alpha*support*broad*(dx-.65*(w@share))
    for key,field in [('kin',centres(t)),('inhibition',centres(dose['sim_response'].astype('d'))),
                      ('change',centres(dose['sim_threshold'].astype('d'))),
                      ('first',z(t)),('mean',centres(dose['sim_inferred'].astype('d')))]:
        for name,grid in [('wide',broad),('activation',activation),('sparse',gate)]:
            for exponent,coef in [('light',.45),('main',.85),('extra',1.35),('twice',2.10)]:
                out=raw.copy()
                out[:,j]+=coef*grid*(field-.65*w)
                yield 'amplitude_'+key+'_'+name+'_'+exponent,out

def issue(tag):
    prefix=HOME/tag
    prefix.mkdir(parents=True,exist_ok=True)
    assert not (prefix/'issued.json').exists()
    pred={}
    for k,m in forecasts():
        assert k not in pred and np.isfinite(m).all()and m.shape==(573,2607)
        pred[k]=stamp(m)
    write(prefix/'issued.json',dict(source=sha(Path(__file__)),projection=PROJECTION,panel=PANEL,
          reference=PRIOR,predictions=pred,measurement_mask=False,held_labels=False,shape=[573,2607]))
    say('FULL',len(pred),sha(prefix/'issued.json'))

def grade(tag,label):
    import migrate22 as bundle
    from profile_grade22 import verify,index,grade_new
    meta,h=verify(bundle,tag)
    ix=index()
    scores={}
    for k,x in forecasts():
        assert meta['predictions'][k]==stamp(x)
        scores[k]=x[ix]
    assert set(scores)==set(meta['predictions'])
    grade_new(label,{tag:h},scores)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        if len(sys.argv)==2:issue(sys.argv[1])
        else:grade(*sys.argv[1:])
